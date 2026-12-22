// Rebuild the figures in docs/img/charts, or check them in CI with --check.
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { release, rollout } from './columns.mjs';
import { speedups, trainingCosts, transfer } from './comparisons.mjs';
import { downloads } from './detectors.mjs';
import { latency } from './latency.mjs';
import { forecast, training } from './lines.mjs';
import { leaderboard } from './leaderboard.mjs';
import { data, cpu, exampleLeaderboard } from './records.mjs';

const output = new URL('../../docs/img/charts/', import.meta.url);
const figures = [
  ['accuracy', release, data.detectors],
  ['leaderboard', (opts, input) => leaderboard(input, opts).svg, exampleLeaderboard],
  ['models-v2', downloads, data.detectors],
  ['prediction-latency', latency, cpu],
  ['omni-forecast', forecast, data.omni_forecast],
  ['world-rollout', rollout, data.world_rollout],
  ['finetune', transfer, data.finetune],
  ['speed-by-size', speedups, data.by_size],
  ['speed', trainingCosts, data.training],
  ['coco-curves', training, data.coco_curves],
];

const expected = new Map();
for (const [name, draw, record] of figures) {
  for (const mode of ['light', 'dark']) {
    for (const narrow of [false, true]) {
      const file = `${name}${narrow ? '-narrow' : ''}-${mode}.svg`;
      expected.set(file, draw({ mode, narrow }, record));
    }
  }
}

if (process.argv.includes('--check')) {
  const problems = [];
  for (const [file, svg] of expected) {
    const url = new URL(file, output);
    if (!existsSync(url)) problems.push(`${file} is missing`);
    else if (readFileSync(url, 'utf8').replace(/\r\n/g, '\n') !== svg) problems.push(`${file} is out of date`);
  }
  for (const file of existsSync(output) ? readdirSync(output) : []) {
    if (!expected.has(file)) problems.push(`Unexpected file ${file}`);
  }
  if (problems.length) {
    console.error(problems.join('\n') + '\nRun node tools/charts/render.mjs and commit the updated figures.');
    process.exit(1);
  }
  console.log(`${expected.size} charts are up to date`);
} else {
  mkdirSync(output, { recursive: true });
  for (const [file, svg] of expected) writeFileSync(new URL(file, output), svg);
  console.log(`Wrote ${expected.size} files to docs/img/charts`);
}
