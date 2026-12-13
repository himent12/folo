// Vision benchmark records, deterministic result synthesis, shared helpers, and demo seeds.
import type {
  BenchAccuracy, BenchCalibration, BenchCalibrationBin, BenchConditionResult, BenchContestant, BenchDetection,
  BenchGeneration, BenchImage, BenchLabelPoint, BenchLocalization, BenchLoopPhase, BenchPlan, BenchPrediction,
  BenchRobustness, BenchScore, BenchSelfLabeling, BenchSource, LabelAgent, LabelAgentId, LabelEffort, LabelUsage,
  Model, StartBenchLoop,
} from '../types';
import { AGENT_NAME } from '../../label';
import { TARGET_PRECISION } from '../../bench/rules';
import {
  axisScores, conditionRetention, expectedCalibrationError, f1, histogramMeanIou, labelOperatingPoint,
  localizationAxis, readiness, retention, robustnessAxis, scoreTotal,
} from '../../bench/score';
import type { MockBench } from './bench';
import { catalog, designPlan, HARDNESS } from './benchCatalog';
import { image, specs, splitOffset, total, type MockDatasetSpec } from './datasets';
import type { ImgSource, MockLabeling } from './label';
import { hash, rng } from './rng';
import { agentCallUsage, clamp, DAY, hex, HOUR, matchDetections, mean, MIN, predictBoxes, r2, r4, SEC, seededOrder } from './util';

/** [msPerPass, msPerImage, params] per architecture. */
export const ARCH_BENCH: Record<string, [number, number, number]> = {
  'folo-n': [3, 2.35, 2_630_000], 'folo-s': [4.2, 4.1, 9_100_000], 'folo-m': [6.5, 7.8, 20_100_000],
  'folo-l': [9, 11.9, 25_400_000], 'folo-x': [13, 18.6, 57_000_000],
  'folo2-n': [2.6, 1.95, 1_980_992], 'folo2-s': [3.6, 3.5, 7_179_024], 'folo2-m': [5.6, 6.6, 18_159_872],
  'folo2-l': [8.4, 11.0, 25_059_616], 'folo2-x': [11.0, 15.8, 47_235_760],
};
export const PER_CALL: Record<LabelAgentId, number> = { claude: 4, codex: 8, antigravity: 8 };
export const CALL_MS = 1500;
export const STOP_MS = 1000;
export const MIN_LABELED_IMAGES = 10;
export const OPEN_BOXES_MAX = 20_000_000;
export let openBoxesMax = OPEN_BOXES_MAX;
export const setOpenBoxesMax = (n: number) => (openBoxesMax = n);
export const SEED_MAX = Number.MAX_SAFE_INTEGER;

export interface Skill {
  map: number; fragility: number; fragile?: Partial<Record<string, number>>; ece: number; iou: number;
  selfRecall: number; labelCurve?: number; calibration?: 'mixed' | 'none'; point?: { precision: number; recall: number };
}
interface ResultInput {
  benchId: string; entryId: string; classes: number; plan: BenchPlan; benchImages: number;
  images: readonly Pick<BenchImage, 'width' | 'height' | 'boxes'>[]; conditions: boolean;
  conditionsRun?: readonly string[] | null; scored: boolean; missing: ReadonlySet<number>; skill: Skill;
}
interface GeneratedResult {
  accuracy: BenchAccuracy; robustness: BenchRobustness | null; calibration: BenchCalibration | null;
  localization: BenchLocalization; self_labeling: BenchSelfLabeling; score: BenchScore;
}
export type BenchImg = BenchImage & { from: ImgSource };
export type MBench = { id: string; name: string; description: string; classes: string[]; createdAt: number; source: BenchSource; sourceName: string; images: BenchImg[]; plan: BenchPlan; seed: number };
export type MEnd = { status: 'done' | 'failed' | 'stopped'; at: number; error: string | null; hint: string | null };
export type MEntry = {
  id: string; benchId: string; name: string; contestant: BenchContestant; createdAt: number; images: number;
  conditions: boolean; scored: boolean; fingerprint: string; missing: number[]; skill: Skill;
  conditionsRun: string[] | null; slot: boolean; startedAt: number | null; duration: number; stopAt: number | null;
  failAfter: { ms: number; error: string; hint: string | null } | null; end: MEnd | null;
  result: GeneratedResult | null; usage: LabelUsage | null; speed: { device: string; ms_per_image: number } | null;
  lastEmit: number; open?: { records: BenchPrediction[]; keys: Set<string>; byKey: Map<string, string>; boxes: number; lastPart: number } | null;
};
export type MLoop = {
  id: string; benchId: string; name: string; createdAt: number; config: StartBenchLoop;
  teacher: { id: string; name: string; arch: string; imgsz: number; skill: Skill }; student: string;
  pool: { images: number; excluded: number }; generations: BenchGeneration[];
  step: { gen: number; phase: BenchLoopPhase; at: number; entryId: string | null } | null;
  gains: number[]; stopAt: number | null; end: MEnd | null; lastEmit: number;
};
export interface BenchHost { models: () => Model[]; datasets: () => MockDatasetSpec[]; labeling: MockLabeling; agents: () => LabelAgent[] }

export function fingerprintOf(b: Pick<MBench, 'images' | 'plan' | 'seed'>): string {
  const plan = b.plan.conditions.map((c) => `${c.condition}:${c.severities.join('.')}:${c.weight}`).join(',');
  const imgs = b.images.map((i) => `${i.file}:${i.boxes.map((x) => `${x.class},${x.x1},${x.y1},${x.x2},${x.y2}`).join(';')}`).join('|');
  return hex(hash(`${imgs}#${plan}#${b.seed}`), 8) + hex(hash(`${b.seed}#${plan}#${imgs.length}`), 8);
}

export const agentEntryName = (agent: LabelAgentId, model: string | null) => (model ? `${AGENT_NAME[agent]} (${model})` : AGENT_NAME[agent]);
export const loopName = (teacher: string) => `${teacher} loop`;
export const studentName = (loop: string, g: number) => `${loop} gen ${g}-best`;

export const makeEntry = (b: MBench, o: Pick<MEntry, 'id' | 'name' | 'contestant' | 'createdAt' | 'skill'> & Partial<MEntry>): MEntry => ({
  benchId: b.id, images: b.images.length, conditions: true, scored: true, fingerprint: fingerprintOf(b),
  missing: [], conditionsRun: null, slot: o.contestant.kind === 'model', startedAt: null, duration: 0,
  stopAt: null, failAfter: null, end: null, result: null, usage: null, speed: null, lastEmit: 0, ...o,
});

export function poolLabels(images: number, perImage: number, seed: string): { boxes: number; labeled: number } {
  const r = rng(hash(`pool:${seed}`));
  const boxes = Math.round(images * perImage * (0.96 + r() * 0.08));
  return { boxes, labeled: Math.min(images, boxes, Math.round(images * (1 - Math.exp(-perImage)) * (0.95 + r() * 0.03))) };
}

export const starvedError = (teacher: string, boxes: number, labeled: number, images: number, threshold: number) => ({
  error: `the teacher '${teacher}' kept ${boxes} ${boxes === 1 ? 'box' : 'boxes'} on ${labeled} of the pool's ${images} images at confidence ${Math.round(threshold * 100) / 100}: too few to train a student on (at least ${MIN_LABELED_IMAGES} images)`,
  hint: 'a lower min_confidence keeps more of its detections (the self-labeling chart of its benchmark entry shows what each confidence costs in precision); a better teacher finds more',
});
export const noThresholdError = (teacher: string) => ({
  error: `'${teacher}' never reaches 90% precision on at least 10 labels on this benchmark, so there is no confidence to label the pool from`,
  hint: "set min_confidence: its entry's self-labeling chart shows what each confidence costs in precision and coverage",
});

export function labelsPerImage(r: Pick<GeneratedResult, 'self_labeling'>, images: number, threshold: number): number {
  const curve = r.self_labeling.curve;
  if (!curve.length || images <= 0) return 0;
  return curve.reduce((a, x) => (Math.abs(x.confidence - threshold) < Math.abs(a.confidence - threshold) ? x : a)).labels / images;
}

export function missingClasses(benchClasses: readonly string[], modelClasses: readonly string[]): number[] {
  const have = new Set(modelClasses.map((c) => c.toLowerCase()));
  return benchClasses.map((c, i) => (have.has(c.toLowerCase()) ? -1 : i)).filter((i) => i >= 0);
}

export function specBenchImgs(spec: MockDatasetSpec, lo = 0, count = total(spec), fileFor?: (dFile: string, i: number) => string): Omit<BenchImg, 'id'>[] {
  return Array.from({ length: count }, (_, k) => {
    const idx = lo + k;
    const d = image(spec, idx);
    return { file: fileFor ? fileFor(d.file, idx) : (d.file.split('/').pop() ?? d.file), width: d.width, height: d.height, boxes: d.boxes, from: { spec, index: idx } };
  });
}

export const sampleImages = (images: Omit<BenchImg, 'id'>[], seed: number, salt: string, max: number): BenchImg[] =>
  seededOrder(images.length, hash(`bench:${seed}:${salt}`)).slice(0, max).map((k, n) => ({ ...images[k]!, id: String(n + 1) }));

const AGENT_QUALITY: Record<string, number> = {
  haiku: 0.62, sonnet: 0.72, opus: 0.78,
  'gemini-4-neon': 0.76, 'gemini-4-hydrogen': 0.73, 'gemini-4-carbon': 0.69, 'gemini-4-argon': 0.66, 'gemini-3.8-flash': 0.64,
};
export function agentSkill(agent: LabelAgentId, model: string | null, effort: string, salt: string): Skill {
  const r = rng(hash(`agent:${salt}`));
  const key = model ?? (agent === 'claude' ? 'haiku' : 'gemini-4-neon');
  const q = agent === 'claude' ? (Object.hasOwn(AGENT_QUALITY, key) ? AGENT_QUALITY[key]! : 0.66) : agent === 'antigravity' ? (Object.hasOwn(AGENT_QUALITY, key) ? AGENT_QUALITY[key]! : 0.72) : 0.6;
  const lift = effort === 'high' ? 0.04 : effort === 'medium' ? 0.02 : 0;
  return {
    map: 0.22 + (q + lift) * 0.22 + r() * 0.02, fragility: 0.55, fragile: { color_cast: 0.4, low_contrast: 0.6 },
    ece: 0, iou: 0.7 + r() * 0.03, selfRecall: 0, point: { precision: 0.88 + (q + lift) * 0.08, recall: q + lift - 0.04 + r() * 0.04 },
  };
}
export const agentUsage = (agent: LabelAgentId, model: string | null, effort: string, passes: number, description: string, salt: string): LabelUsage =>
  agentCallUsage(agent, model, effort, Math.ceil(passes / PER_CALL[agent]!), passes, passes * 5, description.length, salt, 400);

// ---------- Deterministic result synthesis ----------
const [SMALL, LARGE] = [32 * 32, 96 * 96];

export function generateResult(input: ResultInput): GeneratedResult {
  const r = rng(hash(`result:${input.benchId}:${input.entryId}`));
  const jitter = (amp: number) => (r() - 0.5) * 2 * amp;
  const truths = new Array<number>(input.classes).fill(0);
  let [small, medium, large] = [0, 0, 0];
  for (const im of input.images)
    for (const b of im.boxes) {
      truths[b.class] = (truths[b.class] ?? 0) + 1;
      const a = (b.x2 - b.x1) * (b.y2 - b.y1);
      if (a < SMALL) small++; else if (a > LARGE) large++; else medium++;
    }
  const [T, s] = [truths.reduce((a, b) => a + b, 0), input.skill];

  // Accuracy
  const present = truths.map((n, c) => (n > 0 ? c : -1)).filter((c) => c >= 0);
  const known = present.filter((c) => !input.missing.has(c));
  const spread = known.map(() => jitter(0.16));
  const shift = mean(spread);
  const ap = new Map(known.map((c, i) => [c, r4(clamp(s.map * (1 + (spread[i]! - shift)), 0.01, 0.97))]));
  const per_class = present.map((c) => { const a = ap.get(c) ?? 0; return { class: c, truths: truths[c]!, map50_95: a, map50: a > 0 ? r4(clamp(a * 1.36 + 0.07, 0, 0.995)) : 0 }; });
  const map50_95 = r4(mean(per_class.map((p) => p.map50_95)));
  const map50 = r4(mean(per_class.map((p) => p.map50)));
  const map75 = r4(clamp(mean(per_class.map((p) => (p.map50_95 > 0 ? p.map50_95 * 1.07 - 0.015 : 0))), 0, map50));
  const share = present.length ? known.length / present.length : 0;
  const precision = r4(clamp((0.46 + map50_95 * 0.72) * (0.5 + 0.5 * share)));
  const recall = r4(clamp((0.34 + map50_95 * 0.82) * share));
  const hw = 1.2 * Math.sqrt((map50_95 * (1 - map50_95)) / Math.max(1, input.images.length)) + 0.004;
  const skew = r() < 0.4 ? 1 : 0.75 + 0.5 * r();
  const accuracy: BenchAccuracy = {
    map50_95, ci95: [r4(clamp(map50_95 - hw * skew)), r4(clamp(map50_95 + hw / skew))],
    map50, map75, precision, recall, f1: r4(f1(precision, recall)), best_conf: input.scored ? r2(0.24 + r() * 0.24) : 1,
    map_small: small ? r4(clamp(map50_95 * 0.58 + jitter(0.02))) : null,
    map_medium: medium ? r4(clamp(map50_95 * 1.02 + jitter(0.02))) : null,
    map_large: large ? r4(clamp(map50_95 * 1.16 + jitter(0.02))) : null, per_class,
  };

  // Robustness
  let robustness: BenchRobustness | null = null;
  const ran = input.conditions ? input.plan.conditions.filter((c) => !input.conditionsRun || input.conditionsRun.includes(c.condition)) : [];
  if (ran.length) {
    const conditions: BenchConditionResult[] = ran.map((c) => {
      const hard = (Object.hasOwn(HARDNESS, c.condition) ? HARDNESS[c.condition]! : 0.4) * s.fragility * (s.fragile && Object.hasOwn(s.fragile, c.condition) ? s.fragile[c.condition]! : 1);
      const points = c.severities.map((sev) => {
        const keep = clamp(1 - hard * (sev / 5) ** 1.35 + jitter(0.015), 0.02, 1.03);
        const m = r4(map50_95 * keep);
        return { severity: sev, map50_95: m, map50: r4(clamp(map50 * keep ** 0.85, 0, 0.995)), retention: r4(retention(m, map50_95)) };
      });
      return { condition: c.condition, weight: c.weight, retention: r4(conditionRetention(points)), points };
    });
    robustness = { retention: r4(robustnessAxis(conditions) ?? 0), conditions };
  }

  // Calibration
  let calibration: BenchCalibration | null = null;
  const detections = Math.round(T * 1.7 + input.images.length * 0.6);
  if (input.scored && detections > 0 && s.calibration !== 'none') {
    let bins: BenchCalibrationBin[];
    if (s.calibration === 'mixed') {
      bins = [0, 0.34, 0.26, 0.17, 0.1, 0.06, 0.035, 0.02, 0.01, 0.005].map((w, b) => {
        const [count, conf, off] = [b ? Math.max(3, Math.round(detections * w)) : 0, r4(b / 10 + 0.05 + jitter(0.01)), b <= 4 ? 0.07 + jitter(0.01) : -(0.12 + 0.05 * (b - 5))];
        return { lo: b / 10, hi: (b + 1) / 10, count, confidence: count ? conf : null, precision: count ? r4(clamp(conf + off, 0.01, 0.995)) : null };
      });
    } else {
      const raw = [0, 0.21, 0.15, 0.11, 0.09, 0.08, 0.08, 0.08, 0.1, 0.1].map((w, b) => ({ b, n: Math.round(detections * w), conf: b ? r4(b / 10 + 0.05 + jitter(0.015)) : 0 }));
      const gaps = raw.map((x) => (x.n ? x.conf - 0.35 : 0));
      const n = raw.reduce((a, x) => a + x.n, 0);
      const k = s.ece / Math.max(1e-6, raw.reduce((a, x, i) => a + (x.n / n) * Math.abs(gaps[i]!), 0));
      bins = raw.map((x, i) => ({ lo: x.b / 10, hi: (x.b + 1) / 10, count: x.n, confidence: x.n ? x.conf : null, precision: x.n ? r4(clamp(x.conf - k * gaps[i]! + jitter(0.006), 0.01, 0.995)) : null }));
    }
    calibration = { ece: r4(expectedCalibrationError(bins)), detections: bins.reduce((a, x) => a + x.count, 0), bins };
  }

  // Localization
  const matches = Math.round(T * clamp(recall * 1.05));
  const wts = Array.from({ length: 10 }, (_, i) => Math.exp(-(((0.525 + i * 0.05 - (s.iou + 0.015)) / 0.09) ** 2)));
  const wsum = wts.reduce((a, b) => a + b, 0);
  const histogram = wts.map((w) => Math.floor((matches * w) / wsum));
  const peak = wts.indexOf(Math.max(...wts));
  histogram[peak] = histogram[peak]! + (matches - histogram.reduce((a, b) => a + b, 0));
  const meanIou = histogramMeanIou(histogram);
  const localization: BenchLocalization = { mean_iou: meanIou === null ? null : r4(meanIou), matches, histogram };

  // Self-labeling
  let curve: BenchLabelPoint[];
  if (!input.scored) {
    const p = s.point ?? { precision: 0.9, recall: 0.5 };
    const rec = r4(clamp(p.recall * share));
    curve = [{ confidence: 0, precision: r4(p.precision), recall: rec, labels: Math.round((T * rec) / Math.max(0.01, p.precision)) }];
  } else {
    const [rmax, b, target, pmin] = [clamp(0.52 + map50_95 * 0.72, 0, 0.97) * share, s.labelCurve ?? 1.6, s.selfRecall * share, 0.3];
    const pmax = target > 0 ? 0.985 : 0.86;
    const t0 = target > 0 && target < rmax ? 1 - (target / rmax) ** (1 / b) : 0;
    const q = (TARGET_PRECISION + 0.0006 - pmin) / (pmax - pmin);
    const width = 0.08;
    const c = target > 0 ? t0 - width * Math.log(q / (1 - q)) : 0.55;
    curve = Array.from({ length: 101 }, (_, i) => {
      const t = i / 100;
      const rec = r4(rmax * (1 - t) ** b);
      const prec = pmin + (pmax - pmin) / (1 + Math.exp(-(t - c) / width));
      const labels = rec > 0 ? Math.round((T * rec) / prec) : 0;
      return { confidence: t, precision: labels > 0 ? r4(prec) : null, recall: labels > 0 ? rec : 0, labels };
    });
  }
  const op = labelOperatingPoint(curve);
  const [selfRecall, at] = [op.point?.recall ?? 0, op.point ?? curve[0]!];
  const self_labeling: BenchSelfLabeling = {
    target_precision: TARGET_PRECISION, threshold: op.threshold, precision: at.precision ?? 0, recall: selfRecall,
    mean_iou: matches > 0 && localization.mean_iou !== null && at.labels > 0 ? r4(clamp(localization.mean_iou + (op.point ? 0.012 : -0.008), 0.5, 1)) : null,
    labels_per_image: r2(at.labels / Math.max(1, input.images.length)), labels: at.labels, readiness: readiness(selfRecall), curve,
  };

  const axes = axisScores({
    accuracy: map50_95, robustness: robustness ? robustness.retention : null, self_labeling: r4(selfRecall),
    calibration: calibration ? r4(1 - calibration.ece) : null, localization: r4(localizationAxis(localization.mean_iou)),
  });
  const partial = (input.plan.conditions.length > 0 && !robustness) || !calibration || input.images.length < input.benchImages || (!!robustness && robustness.conditions.length < input.plan.conditions.length);
  return { accuracy, robustness, calibration, localization, self_labeling, score: { total: r2(scoreTotal(axes)), partial, axes } };
}

export function imageDetections(
  img: Pick<BenchImage, 'width' | 'height' | 'boxes'>,
  o: { quality: number; seed: number; classes: number; missing: ReadonlySet<number>; bestConf: number; scored: boolean },
): { detections: BenchDetection[]; missed: number; wrong: number } {
  const known = img.boxes.filter((b) => !o.missing.has(b.class));
  const detections: BenchDetection[] = predictBoxes(known, img.width, img.height, o.quality, o.seed, o.classes)
    .filter((b) => !o.missing.has(b.class) && b.score >= (o.scored ? o.bestConf : 0.32))
    .map(({ class: c, x1, y1, x2, y2, score }) => ({ class: c, x1, y1, x2, y2, score: o.scored ? score : 1 }))
    .sort((a, b) => b.score - a.score);
  const { right, matched } = matchDetections(img.boxes, detections);
  return { detections, missed: img.boxes.length - matched, wrong: detections.length - right };
}

// ---------- Demo benchmark seeds ----------
export const POND: MockDatasetSpec = {
  id: 'bench_pond', name: 'pond-cam', path: '', format: 'yolo',
  classes: ['koi', 'goldfish', 'frog'], classWeights: [7, 9, 2], classShape: ['long', 'long', 'round'],
  splits: { train: 240, val: 0, test: 0 }, width: 960, height: 720,
  frames: [{ width: 960, height: 720, weight: 6 }, { width: 720, height: 960, weight: 3 }, { width: 1280, height: 720, weight: 2 }, { width: 960, height: 640, weight: 2 }, { width: 720, height: 1280, weight: 1 }, { width: 1600, height: 520, weight: 1 }],
  meanBoxes: 4.2, emptyRate: 0.03, sizeRange: [0.1, 0.3], brokenLabels: 0, createdAgoS: 0, style: 'pond', seed: 4242,
};
const POND_DESCRIPTION = 'A camera over a garden pond, looking down through the water at koi, goldfish and the odd frog. The water is murky and green, and at dawn and dusk the light is low.';
const NOT_LOGGED_IN = { ms: 300, error: 'Not logged in · Please run /login', hint: 'Sign in to Claude Code on the server’s machine (run `claude` and follow /login), then add the entry again.' };

export function seedBenches(mb: MockBench, t0: number, o: { loopAtGen0?: boolean; failedOnly?: boolean } = {}) {
  const spec = (id: string) => specs.find((s) => s.id === id)!;
  const models = new Map(mb.host.models().map((m) => [m.id, m]));
  const cat = catalog();
  const bench = (b: Omit<MBench, 'plan'> & { plan?: MBench['plan'] }): MBench => { const out: MBench = { ...b, plan: b.plan ?? cat.default_plan }; mb.addBench(out); return out; };
  const valImgs = (s: MockDatasetSpec) => specBenchImgs(s, splitOffset(s, 'val'), s.splits.val);
  const entry = (b: MBench, x: Omit<Parameters<typeof makeEntry>[1], 'createdAt' | 'duration' | 'failAfter'> & { at: number; runs: number; fail?: { ms: number; error: string; hint: string } }): MEntry => {
    const e = makeEntry(b, { ...x, createdAt: x.at, startedAt: x.at + 400, duration: x.runs, failAfter: x.fail ?? null });
    mb.addEntry(e);
    return e;
  };
  const agentEntry = (b: MBench, id: string, agent: LabelAgentId, model: string, effort: LabelEffort, at: number, runs: number, tag: string, fail?: { ms: number; error: string; hint: string }) =>
    entry(b, { id, name: agentEntryName(agent, model), contestant: { kind: 'agent', agent, model, effort }, at, images: 48, conditions: false, scored: false, skill: agentSkill(agent, model, effort, `${b.id}:${tag}`), runs, fail, usage: agentUsage(agent, model, effort, 48, b.description, tag) });
  const model = (id: string, arch: Model['arch'], params = 2_630_000): BenchContestant => { const m = models.get(id); return { kind: 'model', model_id: id, arch: m?.arch ?? arch, params: m?.params ?? params, imgsz: m?.imgsz ?? 640 }; };
  const metric = (id: string, fallback: number) => models.get(id)?.metrics?.map50_95 ?? fallback;
  const gpuSpeed = (ms: number) => ({ device: 'gpu:0', ms_per_image: ms });

  const shapes = spec('ds_shapes');
  const shapesVal = bench({ id: 'bn_5e12', name: 'Shapes val', description: 'Coloured shapes on soft backgrounds, as the shapes dataset has them: a check that a model still finds them when the picture gets worse.', classes: [...shapes.classes], createdAt: t0 - 9 * DAY, source: { kind: 'dataset', dataset_id: shapes.id, split: 'val' }, sourceName: shapes.name, images: sampleImages(valImgs(shapes), 0, 'Shapes val', 500), seed: 0 });
  const [nBest, sBest, base, nLoop, sLoop] = [metric('m_shapes_n', 0.71), metric('m_shapes_s', 0.78), { fragility: 0.95, ece: 0.04, iou: 0.8 }, loopName('shapes-n-best'), loopName('shapes-s-best')];
  const loopGen = (id: string, name: string, arch: Model['arch'], at: number, skill: Skill) =>
    entry(shapesVal, { id, name, contestant: { kind: 'model', model_id: `m_${id.slice(3)}`, arch, params: arch === 'folo-s' ? 9_100_000 : 2_630_000, imgsz: 640 }, at, skill, runs: 2 * MIN, speed: gpuSpeed(arch === 'folo-s' ? 4.1 : 2.35) });
  const n0 = entry(shapesVal, { id: 'be_5a10', name: 'shapes-n-best', contestant: model('m_shapes_n', 'folo-n'), at: t0 - 8 * DAY, skill: { ...base, map: nBest, selfRecall: 0.68 }, runs: 2 * MIN, speed: gpuSpeed(2.35) });
  const n1 = loopGen('be_5a11', studentName(nLoop, 1), 'folo-s', t0 - 8 * DAY + 40 * MIN, { ...base, map: nBest + 0.022, selfRecall: 0.7 });
  const n2 = loopGen('be_5a12', studentName(nLoop, 2), 'folo-s', t0 - 8 * DAY + 80 * MIN, { ...base, map: nBest + 0.041, selfRecall: 0.72 });
  const n3 = loopGen('be_5a13', studentName(nLoop, 3), 'folo-s', t0 - 8 * DAY + 120 * MIN, { ...base, map: nBest + 0.063, selfRecall: 0.74 });
  const s0 = entry(shapesVal, { id: 'be_5a20', name: 'shapes-s-best', contestant: model('m_shapes_s', 'folo-s'), at: t0 - 6 * DAY, skill: { ...base, fragility: 0.85, map: sBest, selfRecall: 0.76 }, runs: 2 * MIN, speed: gpuSpeed(4.1) });
  const s1 = loopGen('be_5a21', studentName(sLoop, 1), 'folo-s', t0 - 6 * DAY + 45 * MIN, { ...base, fragility: 0.85, map: sBest + 0.006, selfRecall: 0.75 });
  const e0 = entry(shapesVal, { id: 'be_5a30', name: models.get('m_shapes_e5')?.name ?? 'shapes-n-early', contestant: model('m_shapes_e5', 'folo-n'), at: t0 - 3 * DAY, skill: { fragility: 1.15, ece: 0.12, iou: 0.72, map: metric('m_shapes_e5', 0.198), selfRecall: 0.0015, labelCurve: 4.4 }, runs: 2 * MIN, speed: gpuSpeed(2.35) });

  const fast = spec('ds_fasteners');
  const fastVal = bench({ id: 'bn_3c90', name: 'Fasteners val', description: 'The inspection camera over the fastener line: steady light from above, parts that tumble, overlap and lie at any angle.', classes: [...fast.classes], createdAt: t0 - 5 * HOUR, source: { kind: 'dataset', dataset_id: fast.id, split: 'val' }, sourceName: fast.name, images: sampleImages(valImgs(fast), 0, 'Fasteners val', 500), seed: 0 });
  const atH = (h: number) => t0 - h * HOUR;
  const f3s1: BenchContestant = { kind: 'model', model_id: 'm_f3s1', arch: 'folo-s', params: 9_100_000, imgsz: 640 };
  entry(fastVal, { id: 'be_f101', name: 'fasteners-s-v1', contestant: f3s1, at: atH(4.8), skill: { map: 0.641, fragility: 0.82, fragile: { distance: 0.9 }, ece: 0.041, iou: 0.81, selfRecall: 0.66 }, runs: 70 * SEC, speed: gpuSpeed(4.1) });
  entry(fastVal, { id: 'be_f100', name: 'fasteners-s-v1', contestant: f3s1, at: atH(30), skill: { map: 0.652, fragility: 0.82, fragile: { distance: 0.9 }, ece: 0.04, iou: 0.81, selfRecall: 0.67 }, runs: 70 * SEC, speed: gpuSpeed(4.3), fingerprint: '0e1d9a7c3b52f846' });
  entry(fastVal, { id: 'be_f102', name: 'yolo26n', contestant: { kind: 'external' }, at: atH(4.1), skill: { map: 0.606, fragility: 0.9, fragile: { low_light: 1.15, sensor_noise: 1.2 }, ece: 0.054, iou: 0.8, selfRecall: 0.6 }, runs: 1500 });
  entry(fastVal, { id: 'be_f103', name: models.get('m_fast_n')?.name ?? 'fasteners-n-best', contestant: model('m_fast_n', 'folo-n'), at: atH(4.6), skill: { map: metric('m_fast_n', 0.6) - 0.008, fragility: 1, ece: 0.047, iou: 0.785, selfRecall: 0.55 }, runs: 50 * SEC, speed: gpuSpeed(2.35) });
  agentEntry(fastVal, 'be_f104', 'claude', 'sonnet', 'medium', atH(3.2), 18 * SEC, 'f104');
  agentEntry(fastVal, 'be_f105', 'codex', 'gpt-6.1-sol', 'low', atH(2.9), 9 * SEC, 'f105');
  const mini = models.get('m_mini_n');
  entry(fastVal, { id: 'be_f106', name: mini?.name ?? 'fasteners-mini-n', contestant: model('m_mini_n', 'folo-n'), at: atH(2.1), missing: missingClasses(fast.classes, mini?.classes ?? ['bolt', 'nut']), skill: { map: metric('m_mini_n', 0.7) * 0.9, fragility: 1.05, ece: 0.06, iou: 0.77, selfRecall: 0.5 }, runs: 48 * SEC, speed: gpuSpeed(2.35) });
  agentEntry(fastVal, 'be_f107', 'claude', 'opus', 'medium', atH(1.2), 18 * SEC, 'f107', NOT_LOGGED_IN);
  entry(fastVal, { id: 'be_f108', name: models.get('m_fast_n_f16')?.name ?? 'fasteners-n-f16', contestant: model('m_fast_n_f16', 'folo-n'), at: t0 - 83 * SEC - 400, skill: { map: metric('m_fast_n', 0.6) - 0.011, fragility: 1.02, ece: 0.05, iou: 0.78, selfRecall: 0.54 }, runs: 150 * SEC, speed: gpuSpeed(1.62) });

  const pond = bench({ id: 'bn_7a41', name: 'Pond fish', description: POND_DESCRIPTION, classes: [...POND.classes], createdAt: t0 - 2 * DAY, source: { kind: 'label_job', job_id: 'lb_8d02' }, sourceName: 'pond-cam', images: sampleImages(specBenchImgs(POND, 0, POND.splits.train, (_, i) => `pond-cam-${String(i + 1).padStart(4, '0')}.jpg`), 0, 'Pond fish', 500), seed: 0, plan: designPlan(POND_DESCRIPTION, 'claude', 'sonnet') });
  entry(pond, { id: 'be_p201', name: 'yolo26n-pond', contestant: { kind: 'external' }, at: t0 - 2 * DAY + 3 * HOUR, skill: { map: 0.472, fragility: 1.2, fragile: { haze: 1.15, color_cast: 1.7, low_contrast: 1.2 }, ece: 0.071, iou: 0.77, selfRecall: 0.39, calibration: 'mixed' }, runs: 1500 });
  agentEntry(pond, 'be_p202', 'claude', 'sonnet', 'medium', t0 - 2 * DAY + 4 * HOUR, 18 * SEC, 'p202');
  entry(pond, { id: 'be_p203', name: 'grounding-dino-t', contestant: { kind: 'external' }, at: t0 - DAY - 2 * HOUR, scored: false, conditionsRun: ['low_light', 'low_contrast', 'haze', 'color_cast'], skill: { map: 0.33, fragility: 0.7, ece: 0, iou: 0.74, selfRecall: 0, point: { precision: 0.84, recall: 0.66 } }, runs: 1500 });
  entry(pond, { id: 'be_p204', name: 'yolo26n-pond-int8', contestant: { kind: 'external' }, at: t0 - DAY + 3 * HOUR, skill: { map: 0.418, fragility: 1.3, fragile: { haze: 1.2, color_cast: 1.6 }, ece: 0.112, iou: 0.74, selfRecall: 0 }, runs: 1500 });
  entry(pond, { id: 'be_p205', name: 'yolo26n-pond-raw', contestant: { kind: 'external' }, at: t0 - DAY + 5 * HOUR, skill: { map: 0.447, fragility: 1.2, fragile: { haze: 1.15, color_cast: 1.7 }, ece: 0, iou: 0.76, selfRecall: 0.3, calibration: 'none' }, runs: 1500 });

  const hard = spec('ds_shapes_hard');
  const tray = bench({ id: 'bn_9f03', name: 'Sorting tray, night shift', description: 'Overhead camera above the sorting tray on the night shift: dim light, and motion blur from the conveyor.', classes: [...hard.classes], createdAt: t0 - 25 * MIN, source: { kind: 'dataset', dataset_id: hard.id, split: 'val' }, sourceName: hard.name, images: sampleImages(valImgs(hard), 7, 'Sorting tray, night shift', 200), seed: 7 });
  if (o.failedOnly) agentEntry(tray, 'be_t301', 'claude', 'haiku', 'medium', t0 - 10 * MIN, 18 * SEC, 't301', NOT_LOGGED_IN);
  mb.advance(t0);

  const seedLoop = (x: { id: string; name: string; teacher: MEntry; teacherModel: string; student: Model['arch']; pool: MockDatasetSpec; gens: MEntry[]; at: number; planned?: number }) => {
    const poolImages = x.pool.splits.train;
    const l: MLoop = {
      id: x.id, benchId: shapesVal.id, name: x.name, createdAt: x.at,
      config: { name: x.name, teacher: x.teacherModel, pool: { kind: 'dataset', dataset_id: x.pool.id, split: 'train' }, generations: x.planned ?? x.gens.length - 1, min_confidence: null, student: { arch: x.student, epochs: 30, imgsz: 640, batch: null, device: 'auto', weights: null, seed: 0 } },
      teacher: { id: x.teacherModel, name: x.teacher.name, arch: (x.teacher.contestant as { arch: string }).arch, imgsz: 640, skill: x.teacher.skill },
      student: x.student, pool: { images: poolImages, excluded: 0 },
      generations: x.gens.map((e, g): BenchGeneration => {
        const res = e.result!;
        let labels: BenchGeneration['labels'] = null;
        if (g > 0) {
          const t = x.gens[g - 1]!;
          const threshold = t.result!.self_labeling.threshold!;
          const kept = poolLabels(poolImages, labelsPerImage(t.result!, t.images, threshold), `${x.id}:${g}`);
          labels = { threshold, images: poolImages, labeled_images: kept.labeled, boxes: kept.boxes, excluded: 0, dataset_id: `ds_${x.id.slice(3)}${g}` };
        }
        return { generation: g, labels, run_id: g ? `run_${x.id.slice(3)}${g}` : null, model_id: g ? (e.contestant as { model_id: string }).model_id : x.teacherModel, model_name: e.name, entry_id: e.id, score: res.score.total, map50_95: res.accuracy.map50_95, ci95: [...res.accuracy.ci95] };
      }),
      step: null, gains: [], stopAt: null, end: { status: 'done', at: (x.gens.at(-1)!.end?.at ?? x.at) + 1000, error: null, hint: null }, lastEmit: 0,
    };
    if (x.planned && x.planned > x.gens.length - 1) {
      const [g, t] = [x.gens.length, x.gens.at(-1)!];
      const threshold = t.result!.self_labeling.threshold;
      const why = threshold === null ? noThresholdError(t.name) : (() => { const kept = poolLabels(poolImages, labelsPerImage(t.result!, t.images, threshold), `${x.id}:${g}`); return starvedError(t.name, kept.boxes, kept.labeled, poolImages, threshold); })();
      l.generations.push({ generation: g, labels: null, run_id: null, model_id: null, model_name: null, entry_id: null, score: null, map50_95: null, ci95: null });
      l.end = { status: 'failed', at: (t.end?.at ?? x.at) + 4 * SEC, error: why.error, hint: why.hint };
    }
    mb.addLoop(l);
  };

  if (models.has('m_fast_n')) { mb.startLoop(fastVal.id, { teacher: 'm_fast_n', pool: { kind: 'dataset', dataset_id: fast.id, split: 'train' }, generations: 2, student: { arch: 'folo-s' } }, t0 - 8 * SEC, 'bl_f3a0'); mb.advance(t0); }
  if (o.loopAtGen0 && models.has('m_fast_n_f16')) { mb.startLoop(fastVal.id, { teacher: 'm_fast_n_f16', pool: { kind: 'dataset', dataset_id: fast.id, split: 'train' }, generations: 2 }, t0 - 20 * SEC, 'bl_g0a1'); mb.advance(t0); }
  seedLoop({ id: 'bl_5h02', name: sLoop, teacher: s0, teacherModel: 'm_shapes_s', student: 'folo-s', pool: hard, gens: [s0, s1], at: t0 - 6 * DAY + 10 * MIN });
  seedLoop({ id: 'bl_07d1', name: nLoop, teacher: n0, teacherModel: 'm_shapes_n', student: 'folo-s', pool: shapes, gens: [n0, n1, n2, n3], at: t0 - 8 * DAY + 5 * MIN });
  if (models.has('m_shapes_e5')) seedLoop({ id: 'bl_9e40', name: loopName(e0.name), teacher: e0, teacherModel: 'm_shapes_e5', student: 'folo-n', pool: shapes, gens: [e0], planned: 2, at: t0 - 3 * DAY + 10 * MIN });
}
