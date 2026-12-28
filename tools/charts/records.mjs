// Check the figures against the published checkpoints and timing records.
import { deepStrictEqual as equal, ok } from 'node:assert';
import { readFileSync } from 'node:fs';
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), 'utf8'));
const markdown = (p) => readFileSync(new URL('../../' + p, import.meta.url), 'utf8').replaceAll('\r\n', '\n');
const tableRow = (...cells) => '| ' + cells.join(' | ') + ' |';

const lines = markdown('docs/BENCHMARKS.md').split('\n'), packed = read('../../bench/baselines/results-blackwell.json'), yolo = read('../../bench/baselines/results-yolo26-coco.json');
export const data = read('./data.json'), cpu = read('../../bench/baselines/results-matched-cpu1.json');
const { rows, metrics } = data.detectors;
equal([yolo.dataset, yolo.images, yolo.imgsz, yolo.conf, yolo.max_det, yolo.rect, yolo.augment, yolo.iou, yolo.precision, yolo.cuda_tf32],
  ['COCO val2017', 5000, 640, 0.001, 300, false, false, 0.7, 'FP32', false], 'YOLO26 accuracy config');
const points = (stats, factor, area) => [stats.AP, stats.AP50, stats.AP75, ...area.map((k) => stats['AP_' + k]), stats.AR100].map((v) => Number((v * factor).toFixed(2)));
equal([metrics, rows.map((r) => r.model)], [['AP', 'AP50', 'AP75', 'AP small', 'AP medium', 'AP large', 'AR100'], ['folo-n', 'yolo26n', 'folo-s', 'yolo26s']]);
for (const row of rows) {
  const { model, bytes, params, gflops } = row, start = '| `' + model + '` ', folo = model.startsWith('folo-');
  ok([bytes, params, gflops].every((n) => Number.isFinite(n) && n > 0), `${model}: invalid cost`);
  const reference = lines.filter((l) => l.startsWith(start + '('));
  ok(lines.includes(tableRow('`' + model + '`', (bytes / 1e6).toFixed(2), params.toLocaleString('en-US'), gflops.toFixed(3), (2 * params).toLocaleString('en-US'))), `${model}: costs differ from docs/BENCHMARKS.md`);
  for (const [mode, label] of folo ? [['rank', '(`models-v2`)'], ['edges', '(`models-v2`, `+edges`)']] : [['e2e', '(end-to-end)'], ['nms', '(NMS)']]) {
    const key = model + '/' + mode, scores = row[mode];
    if (folo) {
      const weights = model === 'folo-n' ? packed.folo_n_lean : packed.folo2_s_default;
      equal([weights.sha256, weights.bytes], [cpu.sha256[model + '.folo'], bytes], key);
      equal(scores, points(weights.evals[mode === 'edges' ? 'sebf_dflrank_edges_iou78' : 'sebf_dflrank_iou78'], 100, ['s', 'm', 'l']), key);
    } else {
      const run = yolo.runs[key];
      equal([run.sha256, run.bytes, run.nms, run.inst_sha256], [cpu.sha256[model + '.pt'], bytes, mode === 'nms', 'e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f'], key);
      equal(run.observed, { [`640x640/torch.float32/${run.nms ? 'False' : 'True'}/False`]: 5000 }, key);
      equal(scores, points(run, 1, ['S', 'M', 'L']), key);
    }
    equal(scores.length, metrics.length);
    ok(scores.every((v) => Number.isFinite(v) && v >= 0 && v <= 100), `${model}: invalid scores`);
    ok(reference.find((l) => l.startsWith(start + label + ' |'))?.endsWith(tableRow(bytes.toLocaleString('en-US'), params.toLocaleString('en-US'), ...scores.map((v) => v.toFixed(2)))), `${key}: scores or sizes differ from docs/BENCHMARKS.md`);
  }
}

const foloRows = rows.filter((r) => r.edges), campaign = markdown('docs/notes/coco-superkd-campaign.md').split('\n'), world = markdown('docs/WORLD.md').split('\n');
for (const { model, previous } of foloRows)
  equal(campaign.find((l) => l.startsWith('| `' + model + '` (published) |'))?.split('|')[6].trim(), previous.toFixed(2), model + ': previous release AP');
for (const row of data.world_rollout.rows)
  for (const [i, precision] of ['FP16', 'FP32'].entries()) {
    const name = `${precision} ${row.steps}-step ${row.label}`;
    ok(world.find((l) => l.startsWith('| ' + name + ' |'))?.endsWith(tableRow(`**${row.ms[i].toFixed(3)}**`, row.fps[i].toFixed(1))), `${name}: check docs/WORLD.md`);
  }
const omni = markdown('docs/OMNI.md').split('#### Axis 3 — Anticipatory future detection').slice(1);
equal(data.omni_forecast.horizons, [1, 2, 4, 8, 16]);
for (const [i, series] of data.omni_forecast.series.entries())
  ok(omni[i].split('\n#### ')[0].includes(tableRow('**`folo-omni-n`**', ...series.values.map((v) => '**' + v.toFixed(4) + '**'))), `${series.label}: check docs/OMNI.md`);

const transfer = lines.join('\n').split('<!-- finetune:end -->')[1].split('**Earlier baseline reading')[0];
const rangeHeader = '| Dataset | `folo-s` range | `yolo26s` range |';
ok(transfer.includes(rangeHeader), 'Check the seed range columns in docs/BENCHMARKS.md');
const ranges = transfer.split(rangeHeader)[1].trim().split('\n\n')[0].split('\n').slice(1), datasets = read('../../bench/finetune/datasets.json');
equal(ranges.length, data.finetune.rows.length);
for (const row of data.finetune.rows) {
  equal(row.train, datasets.find((d) => d.name + ' (' + d.eval_split + ')' === row.dataset).splits.train.images, row.dataset + ' training images');
  const [folo, yoloScore] = row.values.map((v) => (v / 100).toFixed(4));
  ok(transfer.includes(`| ${row.dataset} | ${yoloScore} | **${folo}**`), `${row.label}: check fine-tuning means`);
  ok(ranges.includes(tableRow(row.dataset, ...row.ranges.map((r) => r.map((v) => (v / 100).toFixed(3)).join('–')))), row.dataset + ': check three-seed ranges');
}

const original = read('../../bench/baselines/results-rtx4080s.json');
equal(original.environment.tf32_defaults['cudnn.allow_tf32'], true);
for (const [size, threads] of [['n', 8], ['s', 20]]) {
  const model = 'yolo26' + size;
  for (const row of data.by_size.rows.filter((r) => r.label.startsWith('GPU'))) {
    const source = row.label.startsWith('GPU forward') ? original.gpu_fwd : original.gpu_e2e;
    const precision = row.label.endsWith('FP16') ? 'fp16' : row.yoloTf32 ? 'fp32' : 'fp32-strict';
    const trials = source.filter((r) => r.model === model && r.batch === row.batch && r.precision === precision);
    const measured = row.better === 'lower' ? Number(Math.min(...trials.map((r) => r.median_ms)).toFixed(2)) : Math.round(Math.max(...trials.map((r) => r.throughput_images_per_s)));
    equal(row[size][1], measured, model + ' ' + row.label + ' batch ' + row.batch);
  }
  for (const kind of ['forward', 'e2e']) {
    const best = original.cpu.filter((r) => r.model === model && r.kind.startsWith(kind)).reduce((a, b) => (a.median_ms < b.median_ms ? a : b));
    equal(best.threads, threads);
    const label = kind === 'forward' ? 'CPU forward' : 'CPU predictor';
    equal(Number(best.median_ms.toFixed(1)), data.by_size.rows.find((r) => r.label.startsWith(label))[size][1], model + ' ' + label);
  }
  for (const [i, amp] of [false, true].entries()) {
    const step = original.train_step.find((r) => r.model === model && r.amp === amp);
    const training = data.by_size.rows.find((r) => r.label === (amp ? 'Training step · AMP' : 'Training step · FP32'));
    equal(!!training.yoloTf32, !amp);
    equal(training[size][1], Math.round(step.throughput_images_per_s));
    if (size === 'n') {
      equal(data.training.throughput[i].values, training[size]);
      const wall = original.train.filter((r) => r.model === model && r.amp === amp && r.batch === 16 && r.workers === 8).map((r) => r.epochs[1].images_per_s);
      equal(wall.length, 3);
      equal(data.training.throughput[i + 2].values[1], Math.round(Math.max(...wall)), 'whole trainer');
      equal(data.training.memory[i].values[1], step.max_memory_allocated_mib);
    }
  }
}

const readme = markdown('README.md').split('\n');
const home = markdown('docs/HOME.md').split('\n');
for (const row of foloRows) {
  const name = `[\`${row.model}\`](https://github.com/himent12/folo/releases/download/models-v2/${row.model}.folo)`;
  const label = row.model === 'folo-n' ? 'Nano' : 'Small';
  ok(readme.includes(tableRow(`${label} (\`${row.model}\`)`, (row.bytes / 1e6).toFixed(2) + ' MB',
    row.edges[0].toFixed(2), cpu.measurements[row.model + '/edges'].median_ms.toFixed(2) + ' ms')), row.model + ': check README download, score and CPU time');
  for (const mode of ['edges', 'rank']) {
    const key = row.model + '/' + mode;
    ok(home.includes(tableRow(name, mode === 'edges' ? 'On' : 'Off', row[mode][0].toFixed(2), cpu.measurements[key].median_ms.toFixed(2))), key + ': check docs/HOME.md score and CPU time');
  }
}

equal([cpu.device, cpu.precision, cpu.rayon_threads, cpu.torch_threads, cpu.imgsz, cpu.batch, cpu.conf, cpu.max_det, cpu.rect, cpu.logical_cpus, cpu.cpu_affinity, cpu.monitored_cpus, new Set(cpu.val2017).size],
  ['cpu', 'FP32', 1, 1, 640, 1, 0.25, 300, false, 28, [14], [14, 15], 64]);
ok(cpu.cpu.includes('i7-14700KF'));
equal(Object.keys(cpu.measurements).sort(), rows.flatMap(({ model, edges }) => (edges ? ['rank', 'edges'] : ['nms', 'e2e']).map((m) => model + '/' + m)).sort());
for (const [key, row] of Object.entries(cpu.measurements)) {
  const calls = row.round_ns.flat().sort((a, b) => a - b), middle = calls.length / 2;
  equal([row.round_ns.map((r) => r.length), row.calls, row.median_ms, row.p90_ms],
    [Array(8).fill(64), calls.length, (calls[middle - 1] + calls[middle]) / 2 / 1e6, calls[Math.round((calls.length - 1) * 0.9)] / 1e6], key);
  ok(calls.every((ns) => Number.isSafeInteger(ns) && ns > 0), key);
}

const board = markdown('docs/BENCH.md').split('## Two measured runs')[1].split('**A self-improvement loop.**')[0];
export const exampleLeaderboard = {
  name: 'COCO · Nov 2026', images: 300, fingerprint: '',
  leaderboard: [
    ['folo-n-coco-long (', 'folo-n-coco-long'], ['the same weights as ONNX', 'Long via ONNX'],
    ['folo-n-coco (', 'folo-n-coco'], ['Claude Code, Haiku, 24 images', 'Haiku'],
  ].map(([prefix, name]) => {
    const matches = board.split('\n').filter((l) => l.startsWith('| ' + prefix));
    equal(matches.length, 1, 'Check the November leaderboard in docs/BENCH.md');
    const [, entry, score, accuracy] = matches[0].split('|').map((s) => s.trim());
    const match = /^(\d\.\d+) \((\d\.\d+)–(\d\.\d+)\)$/.exec(accuracy);
    ok(match && /^\d+\.\d+$/.test(score), 'Expected a score, mAP and interval for ' + name);
    return {
      name, score: Number(score), images: Number(/, (\d+) images/.exec(entry)?.[1] ?? 300),
      map50_95: Number(match[1]), ci95: [Number(match[2]), Number(match[3])], stale: false, status: 'done', partial: entry.includes('(partial)'),
    };
  }),
};
