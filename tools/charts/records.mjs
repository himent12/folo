// Check the figures against the published checkpoints and timing records.
import { deepStrictEqual as equal, ok } from 'node:assert';
import { readFileSync } from 'node:fs';
const read = (path) => JSON.parse(readFileSync(new URL(path, import.meta.url), 'utf8'));

const lines = readFileSync(new URL('../../docs/BENCHMARKS.md', import.meta.url), 'utf8').split(/\r?\n/);
export const data = read('./data.json');
export const cpu = read('../../bench/baselines/results-matched-cpu1.json');

// A missing or reordered column must not silently put AP50 in an AP chart.
const { rows, metrics } = data.detectors;
const packed = read('../../bench/baselines/results-blackwell.json');
const yolo = read('../../bench/baselines/results-yolo26-coco.json');
equal([yolo.dataset, yolo.images, yolo.imgsz, yolo.conf, yolo.max_det], ['COCO val2017', 5000, 640, 0.001, 300]);
equal([yolo.rect, yolo.augment, yolo.iou], [false, false, 0.7]);
equal([yolo.precision, yolo.cuda_tf32], ['FP32', false], 'YOLO26 accuracy precision');
const points = (stats, factor, area) =>
  [stats.AP, stats.AP50, stats.AP75, ...area.map((k) => stats['AP_' + k]), stats.AR100].map((value) =>
    Number((value * factor).toFixed(2)),
  );
equal(metrics, ['AP', 'AP50', 'AP75', 'AP small', 'AP medium', 'AP large', 'AR100']);
equal(
  rows.map((r) => r.model),
  ['folo-n', 'yolo26n', 'folo-s', 'yolo26s'],
);
for (const row of rows) {
  const { model, bytes, params, gflops } = row;
  ok(
    [bytes, params, gflops].every((n) => Number.isFinite(n) && n > 0),
    `${model}: invalid cost`,
  );
  const start = '| `' + model + '` ';
  const reference = lines.filter((line) => line.startsWith(start + '('));
  const cost = [
    (bytes / 1e6).toFixed(2),
    params.toLocaleString('en-US'),
    gflops.toFixed(3),
    (2 * params).toLocaleString('en-US'),
  ];
  ok(lines.includes(start + '| ' + cost.join(' | ') + ' |'), `${model}: costs differ from docs/BENCHMARKS.md`);
  // Match the head and checkpoint, not just the model name. FOLO stores fractions and YOLO stores points.
  const folo = model.startsWith('folo-');
  const variants = folo
    ? [['rank', '(`models-v2`)'], ['edges', '(`models-v2`, `+edges`)']]
    : [['e2e', '(end-to-end)'], ['nms', '(NMS)']];
  for (const [mode, label] of variants) {
    const key = model + '/' + mode;
    const scores = row[mode];
    if (folo) {
      const weights = model === 'folo-n' ? packed.folo_n_lean : packed.folo2_s_default;
      equal(weights.sha256, cpu.sha256[model + '.folo'], key);
      equal(weights.bytes, bytes, key);
      const stats = weights.evals[mode === 'edges' ? 'sebf_dflrank_edges_iou78' : 'sebf_dflrank_iou78'];
      equal(scores, points(stats, 100, ['s', 'm', 'l']), key);
    } else {
      const run = yolo.runs[key];
      equal(run.sha256, cpu.sha256[model + '.pt'], key);
      equal(run.bytes, bytes, key);
      equal(run.nms, mode === 'nms', key);
      equal(run.inst_sha256, 'e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f', key);
      equal(run.observed, { [`640x640/torch.float32/${run.nms ? 'False' : 'True'}/False`]: 5000 }, key);
      equal(scores, points(run, 1, ['S', 'M', 'L']), key);
    }
    equal(scores.length, metrics.length);
    ok(
      scores.every((v) => Number.isFinite(v) && v >= 0 && v <= 100),
      `${model}: invalid scores`,
    );
    const line = reference.find((line) => line.startsWith(start + label + ' |'));
    const cells = [
      bytes.toLocaleString('en-US'),
      params.toLocaleString('en-US'),
      ...scores.map((v) => v.toFixed(2)),
    ];
    ok(
      line?.endsWith('| ' + cells.join(' | ') + ' |'),
      `${key}: scores or sizes differ from docs/BENCHMARKS.md`,
    );
  }
}

// Keep the charts with their own experiments. Several earlier runs used the same model names.
const markdown = (path) =>
  readFileSync(new URL('../../' + path, import.meta.url), 'utf8').replaceAll('\r\n', '\n');
const campaign = markdown('docs/notes/coco-superkd-campaign.md').split('\n');
for (const { model, previous } of rows.filter((row) => row.edges)) {
  const entry = campaign.find((line) => line.startsWith('| `' + model + '` (published) |'));
  equal(entry?.split('|')[6].trim(), previous.toFixed(2), model + ': previous release AP');
}
const world = markdown('docs/WORLD.md').split('\n');
for (const row of data.world_rollout.rows) {
  for (const [i, precision] of ['FP16', 'FP32'].entries()) {
    const name = `${precision} ${row.steps}-step ${row.label}`;
    const line = world.find((line) => line.startsWith('| ' + name + ' |'));
    ok(
      line?.endsWith(`| **${row.ms[i].toFixed(3)}** | ${row.fps[i].toFixed(1)} |`),
      `${name}: check docs/WORLD.md`,
    );
  }
}

const omni = markdown('docs/OMNI.md').split('#### Axis 3 — Anticipatory future detection').slice(1);
equal(data.omni_forecast.horizons, [1, 2, 4, 8, 16]);
for (const [i, series] of data.omni_forecast.series.entries()) {
  const table = omni[i].split('\n#### ')[0];
  const values = series.values.map((value) => '**' + value.toFixed(4) + '**');
  ok(table.includes('| **`folo-omni-n`** | ' + values.join(' | ') + ' |'), `${series.label}: check docs/OMNI.md`);
}

const transfer = lines.join('\n').split('<!-- finetune:end -->')[1].split('**Earlier baseline reading')[0];
const rangeHeader = '| Dataset | `folo-s` range | `yolo26s` range |';
ok(transfer.includes(rangeHeader), 'Check the seed range columns in docs/BENCHMARKS.md');
const ranges = transfer.split(rangeHeader)[1].trim().split('\n\n')[0].split('\n').slice(1);
const datasets = read('../../bench/finetune/datasets.json');
equal(ranges.length, data.finetune.rows.length);
for (const row of data.finetune.rows) {
  const spec = datasets.find((d) => d.name + ' (' + d.eval_split + ')' === row.dataset);
  equal(row.train, spec.splits.train.images, row.dataset + ' training images');
  const [folo, yolo] = row.values.map((value) => (value / 100).toFixed(4));
  ok(transfer.includes(`| ${row.dataset} | ${yolo} | **${folo}**`), `${row.label}: check fine-tuning means`);
  const printed = row.ranges.map((range) => range.map((v) => (v / 100).toFixed(3)).join('–'));
  ok(
    ranges.includes('| ' + row.dataset + ' | ' + printed.join(' | ') + ' |'),
    row.dataset + ': check three-seed ranges',
  );
}

// The November rows allow YOLO26 to choose its fastest thread count per model.
// Keep the memory comparison on train_step, separate from whole-trainer allocations.
const original = read('../../bench/baselines/results-rtx4080s.json');
equal(original.environment.tf32_defaults['cudnn.allow_tf32'], true);
for (const [size, threads] of [
  ['n', 8],
  ['s', 20],
]) {
  const model = 'yolo26' + size;

  // The fastest batch-one forward used strict FP32. Other FP32 GPU rows
  // allowed TF32 convolutions in YOLO26. Preserve that distinction in both layouts.
  for (const row of data.by_size.rows.filter((r) => r.label.startsWith('GPU'))) {
    const source = row.label.startsWith('GPU forward') ? original.gpu_fwd : original.gpu_e2e;
    const precision = row.label.endsWith('FP16') ? 'fp16' : row.yoloTf32 ? 'fp32' : 'fp32-strict';
    const trials = source.filter((r) => r.model === model && r.batch === row.batch && r.precision === precision);
    const measured =
      row.better === 'lower'
        ? Number(Math.min(...trials.map((r) => r.median_ms)).toFixed(2))
        : Math.round(Math.max(...trials.map((r) => r.throughput_images_per_s)));
    equal(row[size][1], measured, model + ' ' + row.label + ' batch ' + row.batch);
  }
  for (const kind of ['forward', 'e2e']) {
    const trials = original.cpu.filter((r) => r.model === model && r.kind.startsWith(kind));
    const best = trials.reduce((a, b) => (a.median_ms < b.median_ms ? a : b));
    equal(best.threads, threads);
    const label = kind === 'forward' ? 'CPU forward' : 'CPU predictor';
    const comparison = data.by_size.rows.find((row) => row.label.startsWith(label));
    equal(Number(best.median_ms.toFixed(1)), comparison[size][1], model + ' ' + label);
  }
  for (const [i, amp] of [false, true].entries()) {
    const step = original.train_step.find((r) => r.model === model && r.amp === amp);
    const label = amp ? 'Training step · AMP' : 'Training step · FP32';
    const training = data.by_size.rows.find((row) => row.label === label);
    equal(!!training.yoloTf32, !amp);
    const pair = training[size];
    equal(pair[1], Math.round(step.throughput_images_per_s));
    if (size === 'n') {
      equal(data.training.throughput[i].values, pair);
      // End-to-end throughput uses epoch 2 wall time, not the median steady batch.
      const wall = original.train
        .filter((r) => r.model === model && r.amp === amp && r.batch === 16 && r.workers === 8)
        .map((r) => r.epochs[1].images_per_s);
      equal(wall.length, 3);
      equal(data.training.throughput[i + 2].values[1], Math.round(Math.max(...wall)), 'whole trainer');
      equal(data.training.memory[i].values[1], step.max_memory_allocated_mib);
    }
  }
}

// The README lists accuracy and latency for the same two refinement settings.
const readme = markdown('README.md').split('\n');
for (const row of rows.filter((r) => r.edges)) {
  const download = 'https://github.com/himent12/folo/releases/download/models-v2/' + row.model + '.folo';
  const name = '[`' + row.model + '`](' + download + ')';
  for (const mode of ['edges', 'rank']) {
    const key = row.model + '/' + mode;
    const time = cpu.measurements[key].median_ms;
    const cells = [name, mode === 'edges' ? 'On' : 'Off', row[mode][0].toFixed(2), time.toFixed(2)];
    ok(readme.includes('| ' + cells.join(' | ') + ' |'), key + ': check README score and CPU time');
  }
}

// The SVG names a specific workload and shows p90. Check the samples, units and hardware.
equal([cpu.device, cpu.precision, cpu.rayon_threads, cpu.torch_threads], ['cpu', 'FP32', 1, 1]);
equal([cpu.imgsz, cpu.batch, cpu.conf, cpu.max_det, cpu.rect], [640, 1, 0.25, 300, false]);
ok(cpu.cpu.includes('i7-14700KF'));
equal(cpu.logical_cpus, 28);
equal(cpu.cpu_affinity, [14]);
equal(cpu.monitored_cpus, [14, 15]);
equal(new Set(cpu.val2017).size, 64);
const cases = rows.flatMap(({ model, edges }) =>
  (edges ? ['rank', 'edges'] : ['nms', 'e2e']).map((mode) => model + '/' + mode),
);
equal(Object.keys(cpu.measurements).sort(), cases.sort());
for (const [key, row] of Object.entries(cpu.measurements)) {
  const calls = row.round_ns.flat().sort((a, b) => a - b);
  equal(
    row.round_ns.map((round) => round.length),
    Array(8).fill(64),
    key,
  );
  equal(row.calls, calls.length, key);
  ok(
    calls.every((ns) => Number.isSafeInteger(ns) && ns > 0),
    key,
  );
  const middle = calls.length / 2;
  equal(row.median_ms, (calls[middle - 1] + calls[middle]) / 2 / 1e6, key);
  equal(row.p90_ms, calls[Math.round((calls.length - 1) * 0.9)] / 1e6, key);
}

// The archived server run predates JSON exports. Read the four original rows and their intervals directly.
const board = markdown('docs/BENCH.md').split('## Two measured runs')[1].split('**A self-improvement loop.**')[0];
const examples = [
  ['folo-n-coco-long (', 'folo-n-coco-long'],
  ['the same weights as ONNX', 'Long via ONNX'],
  ['folo-n-coco (', 'folo-n-coco'],
  ['Claude Code, Haiku, 24 images', 'Haiku'],
];
export const exampleLeaderboard = {
  name: 'COCO · Nov 2026',
  images: 300,
  fingerprint: '', // The original report did not include one.
  leaderboard: examples.map(([prefix, name]) => {
    const matches = board.split('\n').filter((line) => line.startsWith('| ' + prefix));
    equal(matches.length, 1, 'Check the November leaderboard in docs/BENCH.md');
    const [, entry, score, accuracy] = matches[0].split('|').map((s) => s.trim());
    const match = /^(\d\.\d+) \((\d\.\d+)–(\d\.\d+)\)$/.exec(accuracy);
    ok(match && /^\d+\.\d+$/.test(score), 'Expected a score, mAP and interval for ' + name);
    return {
      name,
      score: Number(score),
      images: Number(/, (\d+) images/.exec(entry)?.[1] ?? 300),
      map50_95: Number(match[1]),
      ci95: [Number(match[2]), Number(match[3])],
      stale: false,
      status: 'done',
      partial: entry.includes('(partial)'),
    };
  }),
};
