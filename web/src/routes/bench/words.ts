// Shared wording, formatting, and reading helpers for benchmark screens (docs/BENCH.md vocabulary).
import type {
  Bench,
  BenchAccuracy,
  BenchAxis,
  BenchAxisScore,
  BenchCalibration,
  BenchCalibrationBin,
  BenchCatalog,
  BenchEntry,
  BenchGeneration,
  BenchLabelPoint,
  BenchLabels,
  BenchLoop,
  BenchLoopPhase,
  BenchLoopVerdict,
  BenchReadiness,
  BenchResult,
  BenchSelfLabeling,
  BenchSource,
  LabelAgent,
  Model,
  RunStatus,
} from '$lib/api/types';
import { AXIS_NAME, isGeneratedBenchSource, TARGET_PRECISION } from '$lib/bench/rules';
import { MIN_LABELS } from '$lib/bench/score';
import { compact, conf, metric, ms, num, pct, sentence, usd } from '$lib/format';
import { AGENT_NAME } from '$lib/label';
import { modelLabel, tokens } from '../label/words';
import { overlaps } from './leaderboard';

interface OwnStatus {
  status: RunStatus;
  label: string;
}

const pl = (n: number, one: string, many: string) => `${num(n)} ${n === 1 ? one : many}`;
const joinList = (xs: readonly string[], conj: 'or' | 'and', max?: number): string => {
  if (xs.length <= 1) return xs[0] ?? '';
  const shown = max && xs.length > max ? [...xs.slice(0, max), `${num(xs.length - max)} more`] : [...xs];
  return `${shown.slice(0, -1).join(', ')} ${conj} ${shown.at(-1)}`;
};

/** Fewest decimals in [min, max] where `a` and `b` print differently. */
export function digitsApart(a: number, b: number, min = 3, max = 7): number {
  for (let d = min; d < max; d++) if (Math.round(a * 10 ** d) !== Math.round(b * 10 ** d)) return d;
  return max;
}

export const share = (x: number) => (x > 0 && x < 0.01 ? pct(x, 1) : pct(x, 0));
export function shareApart(x: number, ref: number): string {
  if (x === ref) return share(x);
  return pct(x, Math.max(x > 0 && x < 0.01 ? 1 : 0, digitsApart(x * 100, ref * 100, 0, 3)));
}
export const fine = (x: number) => (x > 0 && x < 0.1 ? pct(x, 1) : pct(x, 0));
export const labelsText = (n: number) => pl(n, 'label', 'labels');
export const perImageText = (perImage: number, labels: number) => (labels > 0 && perImage < 0.05 ? 'under 0.1 per image' : `${num(perImage, 1)} per image`);
export const scoreText = (total: number) => num(total, 1);
export const imagesText = (n: number) => pl(n, 'image', 'images');
export const entriesText = (n: number) => pl(n, 'entry', 'entries');
export const classesText = (n: number) => pl(n, 'class', 'classes');
export const conditionsText = (n: number) => pl(n, 'condition', 'conditions');

const SPLIT: Record<string, string> = { train: 'training split', val: 'validation split', test: 'test split' };
export function sourceKind(s: BenchSource): string {
  if (isGeneratedBenchSource(s)) return 'generated scenes';
  return s.kind === 'dataset' ? (SPLIT[s.split ?? 'val'] ?? `${s.split} split`) : 'labeling job';
}
export const sourcePath = (s: BenchSource) =>
  s.kind === 'dataset' ? `/datasets/${encodeURIComponent(s.dataset_id)}` : `/datasets/label/${encodeURIComponent(s.job_id)}`;
export const orList = (names: readonly string[], max = 4) => joinList(names, 'or', max);

export function noModelHelp(b: Pick<Bench, 'classes' | 'source' | 'source_name'>): { title: string; text: string; action: { label: string; path: string } } {
  const title = `No model here knows ${orList(b.classes)}`;
  if (isGeneratedBenchSource(b.source))
    return {
      title,
      text: 'Train a model on a dataset with these classes, or run a coding agent or another model’s predictions instead.',
      action: { label: 'Start a training run', path: '/runs/new' },
    };
  if (b.source.kind === 'dataset')
    return {
      title,
      text: `Train one on ${b.source_name}, or run a coding agent or another model's predictions instead.`,
      action: { label: `Train on ${b.source_name}`, path: `/runs/new?dataset=${encodeURIComponent(b.source.dataset_id)}` },
    };
  return {
    title,
    text: `Make a dataset from the labeling job ${b.source_name} and train a model on it, or run a coding agent or another model's predictions instead.`,
    action: { label: 'Open the labeling job', path: sourcePath(b.source) },
  };
}

export const shortFingerprint = (f: string) => (f.length > 10 ? `${f.slice(0, 4)}…${f.slice(-4)}` : f);

const BASE_STATUS: Record<string, OwnStatus> = {
  done: { status: 'completed', label: 'Done' },
  queued: { status: 'queued', label: 'Queued' },
  stopping: { status: 'stopping', label: 'Stopping' },
  failed: { status: 'failed', label: 'Failed' },
};

export function entryStatus(e: Pick<BenchEntry, 'status'> & Partial<Pick<BenchEntry, 'contestant'>>): OwnStatus {
  if (e.status === 'running') return { status: 'running', label: receiving(e) ? 'Receiving' : 'Running' };
  return BASE_STATUS[e.status] ?? { status: 'stopped', label: 'Stopped' };
}

export function loopStatus(l: Pick<BenchLoop, 'status' | 'phase'> & Partial<Pick<BenchLoop, 'generations'>>): OwnStatus {
  if (l.status === 'running') {
    const now = l.generations ? loopSteps({ status: l.status, phase: l.phase, generations: l.generations }) : null;
    const step = now?.steps.find((x) => x.state === 'now');
    if (now && step) return { status: 'running', label: nowLabel(now.generation, step.phase) };
    return { status: 'running', label: l.phase ? PHASE[l.phase] : 'Running' };
  }
  return BASE_STATUS[l.status] ?? { status: 'stopped', label: 'Stopped' };
}

export const PHASE: Record<BenchLoopPhase, string> = { benchmarking: 'Benchmarking', labeling: 'Labeling', training: 'Training' };

export const VERDICT: Record<BenchLoopVerdict, { word: string; means: string }> = {
  improved: { word: 'Improved', means: "The last generation is above the first teacher's 95% interval: its own labels made a better model." },
  held: { word: 'Held', means: "The last generation is inside the first teacher's 95% interval: no measurable change." },
  regressed: { word: 'Regressed', means: "The last generation is below the first teacher's 95% interval." },
};

export const READINESS: Record<BenchReadiness, string> = { ready: 'Ready', partial: 'Partly ready', not_ready: 'Not ready' };

export function contestantFacts(e: Pick<BenchEntry, 'contestant' | 'scored' | 'name'>, agents?: readonly LabelAgent[]): { arch?: string; facts: string[] } {
  const c = e.contestant;
  if (c.kind === 'model') return { arch: c.arch, facts: [`${compact(c.params)} params`] };
  if (c.kind === 'agent') {
    const model = modelLabel(c.model, agents?.find((x) => x.id === c.agent));
    const name = e.name.toLowerCase();
    return {
      facts: ['Agent', ...(name.includes(AGENT_NAME[c.agent].toLowerCase()) ? [] : [AGENT_NAME[c.agent]]), ...(name.includes(model.toLowerCase()) ? [] : [model]), `${c.effort} effort`],
    };
  }
  return { facts: ['External', e.scored ? 'with confidences' : noConfidences(e)] };
}

export const noConfidences = (e: Pick<BenchEntry, 'contestant'>) => (e.contestant?.kind === 'external' ? 'scored without confidences' : 'no confidences');
export const calibrationNone = (e: Pick<BenchEntry, 'contestant' | 'scored'>) =>
  e.scored ? 'no detection on the unchanged images reached confidence 0.1' : noConfidences(e);
export const givesNone = (e: Pick<BenchEntry, 'contestant'>) => (e.contestant?.kind === 'external' ? 'was scored without confidences' : 'gives no confidences');

export function coverageFacts(
  e: BenchEntry,
  b: Pick<Bench, 'images' | 'classes' | 'plan'> & Partial<Pick<Bench, 'fingerprint'>>,
  conditionsRun: number | undefined = e.status === 'done' ? e.conditions_run : undefined,
): string[] {
  const axis = (a: BenchAxis) => e.score?.axes.find((x) => x.axis === a);
  const out: string[] = [];
  if (b.fingerprint && e.fingerprint && e.fingerprint !== b.fingerprint && e.status === 'done') out.push(STALE_FACT);
  if (e.images < b.images) out.push(`${num(e.images)} of ${num(b.images)} images`);
  const planned = b.plan.conditions.length;
  if (planned && !e.conditions && !receiving(e)) out.push('unchanged only');
  else if (planned && conditionsRun !== undefined && conditionsRun < planned) out.push(`${conditionsRun} of ${planned} conditions`);
  if (!e.scored) out.push(noConfidences(e));
  if (e.missing_classes.length) out.push(`knows ${b.classes.length - e.missing_classes.length} of ${b.classes.length} classes`);
  if (e.scored && e.score && axis('calibration')?.value === null) out.push(CALIBRATION_NONE);
  if (planned && e.conditions && e.score && axis('robustness')?.value === null) out.push('no condition answered whole');
  if (e.score?.partial && !out.some((f) => !f.startsWith('knows') && f !== STALE_FACT)) out.push('some conditions left out');
  return out;
}

export const STALE_FACT = 'earlier version of this benchmark';
export const STALE_HELP =
  'Graded on an earlier version of this benchmark (its fingerprint differs: the engine that grades changed since): its numbers do not compare with the current entries. Run it again to compare.';
export const CALIBRATION_NONE = 'calibration not measured';

export function partialWhy(e: BenchEntry, b: Pick<Bench, 'images' | 'classes' | 'plan'>): string {
  const f = coverageFacts(e, b)
    .filter((x) => !x.startsWith('knows') && x !== STALE_FACT)
    .map((x) => (x === CALIBRATION_NONE ? 'calibration not measured (no detection on the unchanged images reached confidence 0.1)' : x));
  return `Partial: ${f.join(', ')}. It compares only loosely with complete entries.`;
}

export const receiving = (e: Pick<BenchEntry, 'status'> & Partial<Pick<BenchEntry, 'contestant'>>) => e.status === 'running' && e.contestant?.kind === 'external';

const HINT_WORDS: [RegExp, string][] = [
  [/^set min_confidence: its entry's/, 'start a new loop with “Keep labels from confidence” set: its entry’s'],
  [/\ba lower min_confidence\b/, 'a lower confidence (“Keep labels from confidence” in New loop)'],
  [/\bGET \/api\/runs\/\{id\}\/logs says why\b/, 'the log of its training run says why'],
  [/\ba smaller max_images costs\b/, 'fewer images cost'],
];

export function hintText(hint: string | null | undefined): string | null {
  let h = hint ?? '';
  for (const [api, words] of HINT_WORDS) h = h.replace(api, words);
  h = h
    .replace(/\s*\((?:GET|POST|PUT|DELETE) \/api\/[^)]*\)/g, '')
    .replace(/:?\s*\b(?:GET|POST|PUT|DELETE) (?:\/api\/|…\/)\S*.*$/, '')
    .trim();
  return h ? sentence(h) : null;
}

export function unreviewedText(unreviewed: number, labeled: number): string {
  const which =
    unreviewed < labeled
      ? `${num(unreviewed)} of its ${num(labeled)} labeled images ${unreviewed === 1 ? 'has' : 'have'} not been reviewed`
      : labeled === 1
        ? 'Its labeled image has not been reviewed'
        : `None of its ${num(labeled)} labeled images has been reviewed`;
  return `${which}: ${unreviewed === 1 ? 'its' : 'their'} boxes become this benchmark's truth as the agent drew them. Review them on the job's page first, or the benchmark grades agreement with the agent.`;
}

export function progressFacts(e: BenchEntry, catalog?: BenchCatalog): { where: string; pct: string | null } {
  if (e.status === 'queued') return { where: 'Waiting for the GPU', pct: null };
  if (receiving(e)) return { where: 'Receiving predictions', pct: `${num(e.progress.done)} of ${num(e.progress.total)} records` };
  if (e.status === 'stopping') return { where: 'Stopping: ending what is in flight', pct: null };
  const p = e.progress;
  const where = p.condition ? `${catalog?.conditions.find((c) => c.id === p.condition)?.name ?? p.condition}, severity ${p.severity}` : 'Unchanged images';
  return { where, pct: p.total ? `${Math.floor((100 * p.done) / p.total)}%` : null };
}

export const progressShare = (e: Pick<BenchEntry, 'progress'>) => (e.progress.total ? Math.min(1, e.progress.done / e.progress.total) : 0);
export const SPEED_HELP =
  'Wall time per image over the unchanged images, run in batches with the first batch (loading the model, warming up the device) left out: a throughput on this server, not how long one image takes alone.';

export function costFacts(e: Pick<BenchEntry, 'speed' | 'usage' | 'contestant'>): { value: string; sub: string } | null {
  if (e.speed) return { value: ms(e.speed.ms_per_image), sub: `per image · ${e.speed.device}` };
  if (e.usage?.calls) {
    const t = `${tokens(e.usage.input_tokens + e.usage.output_tokens)} tokens`;
    return e.usage.cost_usd !== null ? { value: usd(e.usage.cost_usd), sub: `${num(e.usage.calls)} calls · ${t}` } : { value: t, sub: `${num(e.usage.calls)} calls` };
  }
  return null;
}

export const FINGERPRINT_HELP = 'A hash of the images, their truth, the plan and the seed. Entries compare when their fingerprints agree.';
export const FROZEN = 'This benchmark has finished or running entries; its plan is fixed so they stay comparable.';

// ---------- reading a result ----------

export function plusMinus(v: number, ci: readonly [number, number]): string | null {
  const m = Math.round(v * 1000);
  const lo = Math.round(ci[0] * 1000);
  const hi = Math.round(ci[1] * 1000);
  return m - lo === hi - m ? `± ${num((hi - m) / 1000, 3)}` : null;
}

export const intervalText = (ci: readonly [number, number]) => `${metric(ci[0])}–${metric(ci[1])}`;
export const mapWithInterval = (map: number, ci: readonly [number, number] | null) =>
  ci ? `mAP50-95 ${metric(map)} ${plusMinus(map, ci) ?? `(${intervalText(ci)})`}` : `mAP50-95 ${metric(map)}`;

export function axisPoints(axes: readonly BenchAxisScore[]): Record<BenchAxis, number | null> {
  const w = axes.reduce((s, a) => s + (a.value !== null ? a.weight : 0), 0);
  const out = {} as Record<BenchAxis, number | null>;
  for (const a of axes) out[a.axis] = a.value === null || w <= 0 ? null : (100 * a.weight * a.value) / w;
  return out;
}

export function axisRaw(axis: BenchAxis, r: Pick<BenchResult, 'accuracy' | 'robustness' | 'calibration' | 'localization' | 'self_labeling'>, scored: boolean): string | null {
  switch (axis) {
    case 'accuracy':
      return mapWithInterval(r.accuracy.map50_95, r.accuracy.ci95);
    case 'robustness':
      return r.robustness ? `keeps ${pct(r.robustness.retention, 0)} of its accuracy` : null;
    case 'self_labeling': {
      const s = r.self_labeling;
      if (s.recall > 0) return `labels ${share(s.recall)} of objects, ${labelsText(s.labels)} at ${pct(scored ? TARGET_PRECISION : s.precision, 0)} precision`;
      if (scored) return `never ${pct(TARGET_PRECISION, 0)} right on ${MIN_LABELS} labels or more`;
      return s.labels < MIN_LABELS ? `${labelsText(s.labels)}: too few to judge` : `${shareApart(s.precision, TARGET_PRECISION)} of labels right, under ${pct(TARGET_PRECISION, 0)}`;
    }
    case 'calibration':
      return r.calibration ? `ECE ${num(r.calibration.ece, 2)}` : null;
    case 'localization':
      return r.localization.mean_iou !== null ? `mean IoU ${num(r.localization.mean_iou, 2)}` : 'nothing right to measure';
  }
}

export function axisWhyNot(axis: BenchAxis, e: Pick<BenchEntry, 'conditions' | 'scored' | 'contestant'>, b: Pick<Bench, 'plan'>): string | null {
  if (axis === 'robustness') {
    if (!b.plan.conditions.length) return 'This benchmark’s plan has no conditions, so no entry has this axis.';
    if (!e.conditions)
      return e.contestant.kind === 'agent' ? 'It ran the unchanged images only: for an agent every condition is another call per image.' : 'It ran the unchanged images only.';
    return 'No condition of the plan was answered completely.';
  }
  if (axis === 'calibration') {
    if (!e.scored)
      return e.contestant.kind === 'agent'
        ? 'This agent entry did not report confidences on its detections, so there is nothing to calibrate.'
        : 'It was added as a model that gives no confidences, so it was scored without them, also where its predictions carry scores.';
    return 'No detection on the unchanged images reached confidence 0.1.';
  }
  return null;
}

export function sharesNote(axes: readonly BenchAxisScore[]): string | null {
  const left = axes.filter((a) => a.value === null);
  if (!left.length) return null;
  const kept = axes.length - left.length;
  const w = axes.reduce((s, a) => s + (a.value !== null ? a.weight : 0), 0);
  const n = ['no', 'one', 'two', 'three', 'four', 'five'][kept] ?? String(kept);
  return `${joinList(left.map((a) => AXIS_NAME[a.axis]), 'and')} ${left.length === 1 ? 'was' : 'were'} not measured: the other ${n} ${kept === 1 ? 'axis carries' : 'axes share'} the score, each counting its weight over ${pct(w, 0)}.`;
}

export const intervalReading = (ci: readonly [number, number], images: number) =>
  `Resampling these ${imagesText(images)} puts it between ${metric(ci[0])} and ${metric(ci[1])} (95%). Entries whose intervals overlap are not clearly different on this benchmark; more images make the interval narrower.`;

export type CalibrationTone = 'close' | 'over' | 'under';
const QUOTE_MIN = 20;

export function calibrationReading(c: Pick<BenchCalibration, 'ece' | 'bins'>): { tone: CalibrationTone; sentence: string } {
  const filled = c.bins.filter((b) => b.count > 0 && b.confidence !== null && b.precision !== null);
  const n = filled.reduce((s, b) => s + b.count, 0);
  if (!n) return { tone: 'close', sentence: 'No detection on the unchanged images reached confidence 0.1, so there is nothing to read.' };
  const gapOf = (b: BenchCalibrationBin) => b.confidence! - b.precision!;
  const meaningful = filled.filter((b) => b.count >= Math.max(QUOTE_MIN, 0.05 * n));
  const says = (b: BenchCalibrationBin) => `when it says ${num(b.confidence!, 2)}, it is right ${pct(b.precision!, 0)} of the time`;
  const ece = `ECE ${num(c.ece, 2)}`;
  if (c.ece < 0.03) {
    const near = meaningful.filter((b) => Math.abs(gapOf(b)) <= 0.05).sort((a, b) => b.count - a.count)[0];
    const far = meaningful.some((b) => Math.abs(gapOf(b)) > 0.1);
    const head = near ? `Close to the diagonal (${ece}): ${says(near)}.` : `Close to the diagonal on average (${ece}).`;
    return { tone: 'close', sentence: `${head} ${far ? 'Some of its scores are off by more: read the bins.' : 'Its confidence can be taken at its word.'}` };
  }
  const gap = filled.reduce((s, b) => s + b.count * gapOf(b), 0) / n;
  const over = gap >= 0;
  const pick = meaningful
    .filter((b) => (over ? gapOf(b) >= 0.02 : gapOf(b) <= -0.02))
    .reduce<BenchCalibrationBin | null>((a, b) => (!a || Math.abs(gapOf(b)) > Math.abs(gapOf(a)) ? b : a), null);
  const what = pick ? says(pick) : `on average it is right ${num(Math.abs(gap) * 100, 0)} points ${over ? 'less' : 'more'} often than it says (${ece})`;
  return over
    ? { tone: 'over', sentence: `Overconfident: ${what}. Trust its high scores less than they claim.` }
    : { tone: 'under', sentence: `Underconfident: ${what}. Its scores undersell it.` };
}

export const READINESS_MEANS: Record<BenchReadiness, string> = {
  ready: 'It labels at least half of all objects by itself with 9 in 10 labels right: enough to train its successor on.',
  partial: 'It labels a quarter to half of all objects that way: its labels help, and people label the rest.',
  not_ready: 'It labels less than a quarter of all objects that way, or never gets 9 in 10 right: its own labels would not train a model.',
};

export function selfLabelReading(
  s: Pick<BenchSelfLabeling, 'threshold' | 'precision' | 'recall' | 'mean_iou' | 'labels_per_image' | 'labels' | 'curve'>,
  scored: boolean,
  e?: Pick<BenchEntry, 'contestant'>,
): string {
  const per = perImageText(s.labels_per_image, s.labels);
  const iou = s.mean_iou !== null ? `, mean IoU ${num(s.mean_iou, 2)}` : '';
  if (!scored) {
    const head = `It ${e ? givesNone(e) : 'gives no confidences'}, so it has one operating point: its ${labelsText(s.labels)} (${per}) ${s.labels === 1 ? 'is' : 'are'}`;
    if (s.recall > 0) return `${head} ${pct(s.precision, 0)} right and cover ${share(s.recall)} of all objects${iou}.`;
    if (s.labels < MIN_LABELS) return `${head} ${pct(s.precision, 0)} right: too few to rest a label set on (it takes at least ${MIN_LABELS}).`;
    return `${head} ${shareApart(s.precision, TARGET_PRECISION)} right, short of the ${pct(TARGET_PRECISION, 0)} a label set to train on needs.`;
  }
  if (s.threshold !== null)
    return `From confidence ${conf(s.threshold)} up: ${labelsText(s.labels)} (${per}), ${pct(s.precision, 0)} right, ${share(s.recall)} of all objects${iou}.`;
  const best = s.curve
    .filter((p) => p.precision !== null && p.labels >= MIN_LABELS)
    .reduce<BenchLabelPoint | null>((a, p) => (!a || p.precision! > a.precision! ? p : a), null);
  const few = s.curve.filter((p) => p.precision !== null && p.labels > 0 && p.labels < MIN_LABELS && p.precision >= TARGET_PRECISION).sort((a, b) => a.confidence - b.confidence)[0];
  const most = best ? `: the best is ${shareApart(best.precision!, TARGET_PRECISION)} right, from ${conf(best.confidence)} up (${labelsText(best.labels)})` : '';
  const handful = few ? ` From ${conf(few.confidence)} up its ${labelsText(few.labels)} ${few.labels === 1 ? 'is' : 'are'} ${pct(few.precision!, 0)} right, too few to rest a threshold on.` : '';
  return `No confidence keeps ${MIN_LABELS} labels or more of which ${pct(TARGET_PRECISION, 0)} are right${most}, so none is kept as a label.${handful} All its detections together: ${pl(s.labels, 'detection', 'detections')} (${per}), ${fine(s.precision)} right.`;
}

export function robustnessReading(
  conditions: readonly { condition: string; retention: number; points: readonly { severity: number; retention: number }[] }[],
  name: (id: string) => string,
): string {
  if (!conditions.length) return '';
  const worst = conditions.reduce((a, c) => (c.retention < a.retention ? c : a));
  const best = conditions.reduce((a, c) => (c.retention > a.retention ? c : a));
  const low = worst.points.reduce((a, p) => (p.retention < a.retention ? p : a), worst.points[0] ?? { severity: 0, retention: worst.retention });
  const hard = `Hardest: ${name(worst.condition)}, ${pct(low.retention, 0)} kept at severity ${low.severity}.`;
  return conditions.length === 1 ? hard : `${hard} Easiest: ${name(best.condition)}, ${pct(best.retention, 0)} kept on average.`;
}

export const keptText = (r: number) => pct(r, 0);

// ---------- comparing entries ----------

export const overlapAsPrinted = overlaps;

export function intervalsVerdict(items: readonly { name: string; map: number; ci: readonly [number, number] | null }[]): string {
  const known = items.filter((i): i is { name: string; map: number; ci: readonly [number, number] } => !!i.ci);
  if (known.length < 2) return '';
  const [lead, ...rest] = [...known].sort((a, b) => b.map - a.map);
  const tied = rest.filter((x) => overlapAsPrinted(x.ci, lead!.ci));
  const behind = rest.filter((x) => !tied.includes(x));
  if (known.length === 2)
    return tied.length
      ? `Not clearly different on this benchmark: their 95% intervals overlap.`
      : `${lead!.name} is clearly ahead on mAP50-95: its interval is above ${rest[0]!.name}’s.`;
  if (!behind.length) return `Against ${lead!.name}, the highest: every other interval overlaps ${lead!.name}’s, so none is clearly different from it on this benchmark.`;
  if (!tied.length) return `${lead!.name} is clearly ahead on mAP50-95: its interval is above each of the others’.`;
  const v = (xs: readonly unknown[], one: string, many: string) => (xs.length === 1 ? one : many);
  return `Against ${lead!.name}, the highest: ${joinList(tied.map((x) => x.name), 'and')} ${v(tied, 'overlaps', 'overlap')} its interval, so ${v(tied, 'is', 'are')} not clearly different from it; ${joinList(behind.map((x) => x.name), 'and')} ${v(behind, 'is', 'are')} clearly below it.`;
}

export function compareCaveats(entries: readonly BenchEntry[], b: Pick<Bench, 'images' | 'classes' | 'plan'> & Partial<Pick<Bench, 'fingerprint'>>): { id: string; text: string }[] {
  const out: { id: string; text: string }[] = [];
  const planned = b.plan.conditions.length;
  for (const e of entries)
    if (b.fingerprint && e.fingerprint && e.fingerprint !== b.fingerprint)
      out.push({ id: e.id, text: `${e.name} was graded on an earlier version of this benchmark (another fingerprint: the engine changed since): its numbers do not compare with the others’, and it is left out of “best” and the intervals’ verdict. Run it again to compare.` });
  for (const e of entries) {
    if (e.images < b.images) out.push({ id: e.id, text: `${e.name} ran ${num(e.images)} of ${num(b.images)} images: its interval is wider and its score partial.` });
    if (planned && !e.conditions) out.push({ id: e.id, text: `${e.name} ran the unchanged images only: it has no robustness to compare.` });
    else if (planned && e.conditions_run < planned) out.push({ id: e.id, text: `${e.name} ran ${e.conditions_run} of ${planned} conditions: its robustness is over those.` });
    if (!e.scored) out.push({ id: e.id, text: `${e.name} ${givesNone(e)}: its AP comes from one precision–recall point. Compare it on precision, recall and self-labeling rather than mAP.` });
    if (e.missing_classes.length) out.push({ id: e.id, text: `${e.name} knows ${b.classes.length - e.missing_classes.length} of ${b.classes.length} classes: its AP on the others is 0.` });
  }
  return out;
}

// ---------- loops ----------

export const loopQuestion = (teacher: string, pool: string, studentArch: string | null, generations: number) =>
  `Can ${teacher} label ${pool} well enough, by itself, to train ${studentArch ? `a better ${studentArch}` : 'a better model'}${generations > 1 ? ', generation after generation' : ''}?`;

export function loopVerdictText(l: Pick<BenchLoop, 'verdict' | 'generations'>): string | null {
  const first = l.generations[0];
  const last = l.generations.at(-1);
  if (!l.verdict || !first?.ci95 || last?.map50_95 == null) return null;
  const edge = l.verdict === 'improved' ? first.ci95[1] : l.verdict === 'regressed' ? first.ci95[0] : null;
  const d = edge === null ? 3 : digitsApart(last.map50_95, edge);
  const g = `generation ${last.generation} (${num(last.map50_95, d)})`;
  const iv = `the first teacher’s 95% interval (${num(first.ci95[0], d)}–${num(first.ci95[1], d)})`;
  if (l.verdict === 'improved') return `Improved: ${g} is above ${iv}. Its own labels made a better model.`;
  if (l.verdict === 'regressed') return `Regressed: ${g} is below ${iv}.`;
  return `Held: ${g} is inside ${iv}: no measurable change.`;
}

export const LOOP_CAVEAT = 'A loop is as honest as its benchmark is held out: if the teacher trained on the benchmark’s images, every generation inherits that.';

export function loopPlanText(o: { generations: number; epochs: number; poolImages: number | null; teacherEntry: boolean }): string {
  const g = o.generations;
  const entries = g + (o.teacherEntry ? 0 : 1);
  const on = o.poolImages !== null ? ` on up to ${imagesText(o.poolImages)}` : '';
  return `${pl(g, 'generation', 'generations')}: ${g} training ${g === 1 ? 'run' : 'runs'} of ${pl(o.epochs, 'epoch', 'epochs')}${on}, ${num(entries)} benchmark ${entries === 1 ? 'entry' : 'entries'}`;
}

export function teacherEligibility(m: Pick<Model, 'classes'>, b: Pick<Bench, 'classes'>): { ok: true } | { ok: false; why: string } {
  const mine = m.classes.map((c) => c.toLowerCase());
  const theirs = b.classes.map((c) => c.toLowerCase());
  if (mine.length === theirs.length && mine.every((c, i) => c === theirs[i])) return { ok: true };
  const known = theirs.filter((c) => mine.includes(c)).length;
  if (known === theirs.length && mine.length === theirs.length) return { ok: false, why: 'Same classes in another order: labels are written by class index' };
  if (!known) return { ok: false, why: `None of these classes (it knows ${classesText(m.classes.length)})` };
  if (known === theirs.length) return { ok: false, why: `Knows ${classesText(m.classes.length)}, more than these ${theirs.length}` };
  return { ok: false, why: `Knows ${known} of these ${theirs.length} classes` };
}

export const LOOP_STEPS: { phase: BenchLoopPhase; name: string }[] = [
  { phase: 'labeling', name: 'Teacher labels the pool' },
  { phase: 'training', name: 'Student trains' },
  { phase: 'benchmarking', name: 'Benchmark grades the student' },
];
export const TEACHER_STEP: { phase: BenchLoopPhase; name: string } = { phase: 'benchmarking', name: 'Benchmark grades the teacher' };
export type StepState = 'done' | 'now' | 'next';

const stepDone = (g: BenchGeneration, phase: BenchLoopPhase) =>
  phase === 'labeling' ? g.labels !== null : phase === 'training' ? g.model_id !== null : g.map50_95 !== null;

export function loopSteps(l: Pick<BenchLoop, 'status' | 'phase' | 'generations'>): { generation: number; steps: { phase: BenchLoopPhase; name: string; state: StepState }[] } | null {
  if (l.status !== 'running' && l.status !== 'stopping') return null;
  const g = l.generations.at(-1);
  if (!g) return null;
  let now = false;
  const steps = (g.generation === 0 ? [TEACHER_STEP] : LOOP_STEPS).map((st) => {
    const done = stepDone(g, st.phase);
    const state: StepState = done ? 'done' : now ? 'next' : 'now';
    if (!done) now = true;
    return { ...st, state };
  });
  return { generation: g.generation, steps };
}

const nowLabel = (generation: number, phase: BenchLoopPhase) =>
  generation === 0 ? 'Benchmarking the teacher' : phase === 'labeling' ? `Labeling for gen ${generation}` : `${PHASE[phase]} gen ${generation}`;

export const THIN_LABELS = 0.1;
export function labelsLine(l: Pick<BenchLabels, 'threshold' | 'images' | 'labeled_images' | 'boxes' | 'excluded'>): { text: string; thin: boolean } {
  const left = l.excluded ? `; ${num(l.excluded)} left out as benchmark ${l.excluded === 1 ? 'image' : 'images'}` : '';
  return {
    text: `kept ${pl(l.boxes, 'box', 'boxes')} on ${num(l.labeled_images)} of ${num(l.images)} pool ${l.images === 1 ? 'image' : 'images'} from confidence ${conf(l.threshold)}${left}`,
    thin: l.images > 0 && l.labeled_images / l.images < THIN_LABELS,
  };
}

export const MIN_LABELED_IMAGES = 10;
export const STARVED_RECALL = 0.1;

export interface LabelForecast {
  threshold: number | null;
  from: 'entry' | 'chosen' | 'none';
  precision: number | null;
  recall: number;
  perImage: number;
  readiness: BenchReadiness;
  images: number | null;
  starved: boolean;
  stops: boolean;
}

export const labelPointAt = (curve: readonly BenchLabelPoint[], c: number) =>
  curve.length ? curve.reduce((a, p) => (Math.abs(p.confidence - c) < Math.abs(a.confidence - c) ? p : a)) : null;

export function labelForecast(
  s: Pick<BenchSelfLabeling, 'threshold' | 'readiness' | 'curve'>,
  entryImages: number,
  poolImages: number | null,
  chosen: number | null,
): LabelForecast {
  const from: LabelForecast['from'] = chosen !== null ? 'chosen' : s.threshold !== null ? 'entry' : 'none';
  const threshold = chosen ?? s.threshold;
  if (threshold === null) return { threshold: null, from, precision: null, recall: 0, perImage: 0, readiness: s.readiness, images: null, starved: true, stops: true };
  const p = labelPointAt(s.curve, threshold);
  const recall = p?.recall ?? 0;
  const perImage = p && entryImages > 0 ? p.labels / entryImages : 0;
  const images = poolImages !== null ? Math.round(poolImages * (1 - Math.exp(-perImage))) : null;
  const stops = images !== null && images < MIN_LABELED_IMAGES;
  return { threshold, from, precision: p?.precision ?? null, recall, perImage, readiness: s.readiness, images, starved: stops || recall < STARVED_RECALL || (from !== 'chosen' && s.readiness === 'not_ready'), stops };
}

export function forecastText(f: LabelForecast, poolImages: number | null): { title: string | null; text: string; remedy: string | null } {
  if (f.threshold === null)
    return {
      title: 'Its entry found no threshold: choose a confidence',
      text: `No confidence keeps ${MIN_LABELS} labels or more of which ${pct(TARGET_PRECISION, 0)} are right, so there is no threshold to keep its labels from, and a loop never guesses one: without a confidence set here it stops before labeling.`,
      remedy: 'What the one you type keeps, and how many of those are right, shows here.',
    };
  const right = (x: number) => (f.from === 'chosen' ? shareApart(x, TARGET_PRECISION) : share(x));
  const what = f.precision === null ? 'it keeps no detection there' : `${right(f.precision)} of its labels are right ${f.starved ? 'but' : 'and'} they cover ${share(f.recall)} of all objects`;
  const pool = f.images !== null && poolImages !== null ? `: about ${num(f.images)} of the pool’s ${num(poolImages)} images would get a box` : '';
  const at = f.from === 'entry' ? `At its own threshold, ${conf(f.threshold)}, ${what} (${READINESS[f.readiness].toLowerCase()})${pool}.` : `From ${conf(f.threshold)}, ${what}${pool}.`;
  const cost = f.from === 'chosen' && f.precision !== null && f.precision < TARGET_PRECISION ? ` That is under the ${pct(TARGET_PRECISION, 0)} right a label set to train on needs: the student learns from its wrong labels too.` : '';
  if (!f.starved) return { title: null, text: at + cost, remedy: null };
  return {
    title: f.stops ? 'Too few labels: the loop would stop at labeling' : 'Too few labels to train a student on',
    text: `${at}${cost} ${f.stops ? `A loop stops when fewer than ${MIN_LABELED_IMAGES} pool images get a box.` : 'A student learns little from so few.'}`,
    remedy: `${f.from === 'chosen' ? 'A still lower' : 'A lower'} confidence keeps more of its detections, fewer of them right.`,
  };
}

export const bestF1Conf = (a: Pick<BenchAccuracy, 'f1' | 'best_conf'>) => (a.f1 > 0 ? a.best_conf : null);

export function imagesShownText(at: number, bestConf: number | null, noneMade: boolean): string {
  if (bestConf !== null && at === bestConf) return `Its detections from confidence ${conf(at)} up (its best F1), on the unchanged images.`;
  if (at <= 0) return noneMade ? 'It made no detections on the unchanged images.' : 'Its detections at every confidence (there is no best-F1 confidence), on the unchanged images.';
  return bestConf !== null
    ? `Its detections from confidence ${conf(at)} up, on the unchanged images.`
    : `Its detections from confidence ${conf(at)} up, on the unchanged images: an older FOLO graded it, and running the benchmark again shows every detection.`;
}

export const lowerConfidence = (threshold: number, bestConf: number | null) =>
  Math.max(0.05, Math.round((bestConf !== null && bestConf < threshold ? bestConf : threshold - 0.2) * 100) / 100);

export function roundToTotal(values: readonly (number | null)[], total: number, decimals = 1): (number | null)[] {
  const k = 10 ** decimals;
  const raw = values.map((v) => (v === null ? null : v * k));
  const out = raw.map((v) => (v === null ? null : Math.floor(v)));
  let left = Math.round(total * k) - out.reduce<number>((s, v) => s + (v ?? 0), 0);
  const order = raw
    .map((v, i) => ({ i, rem: v === null ? -1 : v - Math.floor(v) }))
    .filter((x) => x.rem >= 0)
    .sort((a, b) => b.rem - a.rem);
  for (const { i } of order) {
    if (left <= 0) break;
    out[i] = out[i]! + 1;
    left--;
  }
  return out.map((v) => (v === null ? null : v / k));
}

export function loopErrorField(e: { code?: string; message?: string } | null | undefined, hasWeights: boolean): 'epochs' | 'imgsz' | 'weights' | 'arch' | null {
  if (!e?.code) return null;
  const m = (e.message ?? '').toLowerCase();
  if (e.code === 'model_not_found') return hasWeights && !/teacher/.test(m) ? 'weights' : null;
  if (e.code !== 'invalid_config' && e.code !== 'invalid_body') return null;
  if (/\bimgsz\b|image size/.test(m)) return 'imgsz';
  if (/\bepochs?\b/.test(m)) return 'epochs';
  if (/\bweights\b/.test(m)) return 'weights';
  if (/\barch\b|architecture/.test(m)) return 'arch';
  return null;
}
