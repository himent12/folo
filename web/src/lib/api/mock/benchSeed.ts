// Seeded demo vision benchmarks (Shapes val, Fasteners val, Pond fish, Sorting tray), entries, and loops.

import type { BenchContestant, BenchGeneration, LabelAgentId, LabelEffort, Model } from '../types';
import {
  agentEntryName, agentSkill, agentUsage, labelsPerImage, loopName, makeEntry, missingClasses,
  noThresholdError, poolLabels, sampleImages, specBenchImgs, starvedError, studentName,
  type MBench, type MEntry, type MLoop, type MockBench,
} from './bench';
import { catalog, designPlan } from './benchCatalog';
import type { Skill } from './benchResults';
import { specs, splitOffset, type MockDatasetSpec } from './datasets';
import { DAY, HOUR, MIN, SEC } from './util';

export const POND: MockDatasetSpec = {
  id: 'bench_pond', name: 'pond-cam', path: '', format: 'yolo',
  classes: ['koi', 'goldfish', 'frog'], classWeights: [7, 9, 2], classShape: ['long', 'long', 'round'],
  splits: { train: 240, val: 0, test: 0 }, width: 960, height: 720,
  frames: [
    { width: 960, height: 720, weight: 6 }, { width: 720, height: 960, weight: 3 }, { width: 1280, height: 720, weight: 2 },
    { width: 960, height: 640, weight: 2 }, { width: 720, height: 1280, weight: 1 }, { width: 1600, height: 520, weight: 1 },
  ],
  meanBoxes: 4.2, emptyRate: 0.03, sizeRange: [0.1, 0.3], brokenLabels: 0, createdAgoS: 0, style: 'pond', seed: 4242,
};

export const POND_DESCRIPTION =
  'A camera over a garden pond, looking down through the water at koi, goldfish and the odd frog. The water is murky and green, and at dawn and dusk the light is low.';

const NOT_LOGGED_IN = { ms: 300, error: 'Not logged in · Please run /login', hint: 'Sign in to Claude Code on the server’s machine (run `claude` and follow /login), then add the entry again.' };

export function seedBenches(mb: MockBench, t0: number, o: { loopAtGen0?: boolean; failedOnly?: boolean } = {}) {
  const spec = (id: string) => specs.find((s) => s.id === id)!;
  const models = new Map(mb.host.models().map((m) => [m.id, m]));
  const cat = catalog();

  const bench = (b: Omit<MBench, 'plan'> & { plan?: MBench['plan'] }): MBench => {
    const out: MBench = { ...b, plan: b.plan ?? cat.default_plan };
    mb.addBench(out);
    return out;
  };
  const valImgs = (s: MockDatasetSpec) => specBenchImgs(s, splitOffset(s, 'val'), s.splits.val);

  const entry = (b: MBench, x: Omit<Parameters<typeof makeEntry>[1], 'createdAt' | 'duration' | 'failAfter'> & { at: number; runs: number; fail?: { ms: number; error: string; hint: string } }): MEntry => {
    const e = makeEntry(b, { ...x, createdAt: x.at, startedAt: x.at + 400, duration: x.runs, failAfter: x.fail ?? null });
    mb.addEntry(e);
    return e;
  };

  const agentEntry = (b: MBench, id: string, agent: LabelAgentId, model: string, effort: LabelEffort, at: number, runs: number, tag: string, fail?: { ms: number; error: string; hint: string }) =>
    entry(b, {
      id, name: agentEntryName(agent, model), contestant: { kind: 'agent', agent, model, effort }, at, images: 48,
      conditions: false, scored: false, skill: agentSkill(agent, model, effort, `${b.id}:${tag}`), runs, fail,
      usage: agentUsage(agent, model, effort, 48, b.description, tag),
    });

  const model = (id: string, arch: Model['arch'], params = 2_630_000): BenchContestant => {
    const m = models.get(id);
    return { kind: 'model', model_id: id, arch: m?.arch ?? arch, params: m?.params ?? params, imgsz: m?.imgsz ?? 640 };
  };
  const metric = (id: string, fallback: number) => models.get(id)?.metrics?.map50_95 ?? fallback;
  const gpuSpeed = (ms: number) => ({ device: 'gpu:0', ms_per_image: ms });

  // ---------- Shapes val ----------
  const shapes = spec('ds_shapes');
  const shapesVal = bench({
    id: 'bn_5e12', name: 'Shapes val',
    description: 'Coloured shapes on soft backgrounds, as the shapes dataset has them: a check that a model still finds them when the picture gets worse.',
    classes: [...shapes.classes], createdAt: t0 - 9 * DAY,
    source: { kind: 'dataset', dataset_id: shapes.id, split: 'val' }, sourceName: shapes.name,
    images: sampleImages(valImgs(shapes), 0, 'Shapes val', 500), seed: 0,
  });
  const nBest = metric('m_shapes_n', 0.71);
  const sBest = metric('m_shapes_s', 0.78);
  const base = { fragility: 0.95, ece: 0.04, iou: 0.8 };
  const nLoop = loopName('shapes-n-best');
  const sLoop = loopName('shapes-s-best');
  const loopGen = (id: string, name: string, arch: Model['arch'], at: number, skill: Skill) =>
    entry(shapesVal, { id, name, contestant: { kind: 'model', model_id: `m_${id.slice(3)}`, arch, params: arch === 'folo-s' ? 9_100_000 : 2_630_000, imgsz: 640 }, at, skill, runs: 2 * MIN, speed: gpuSpeed(arch === 'folo-s' ? 4.1 : 2.35) });

  const n0 = entry(shapesVal, { id: 'be_5a10', name: 'shapes-n-best', contestant: model('m_shapes_n', 'folo-n'), at: t0 - 8 * DAY, skill: { ...base, map: nBest, selfRecall: 0.68 }, runs: 2 * MIN, speed: gpuSpeed(2.35) });
  const n1 = loopGen('be_5a11', studentName(nLoop, 1), 'folo-s', t0 - 8 * DAY + 40 * MIN, { ...base, map: nBest + 0.022, selfRecall: 0.7 });
  const n2 = loopGen('be_5a12', studentName(nLoop, 2), 'folo-s', t0 - 8 * DAY + 80 * MIN, { ...base, map: nBest + 0.041, selfRecall: 0.72 });
  const n3 = loopGen('be_5a13', studentName(nLoop, 3), 'folo-s', t0 - 8 * DAY + 120 * MIN, { ...base, map: nBest + 0.063, selfRecall: 0.74 });
  const s0 = entry(shapesVal, { id: 'be_5a20', name: 'shapes-s-best', contestant: model('m_shapes_s', 'folo-s'), at: t0 - 6 * DAY, skill: { ...base, fragility: 0.85, map: sBest, selfRecall: 0.76 }, runs: 2 * MIN, speed: gpuSpeed(4.1) });
  const s1 = loopGen('be_5a21', studentName(sLoop, 1), 'folo-s', t0 - 6 * DAY + 45 * MIN, { ...base, fragility: 0.85, map: sBest + 0.006, selfRecall: 0.75 });
  const e0 = entry(shapesVal, { id: 'be_5a30', name: models.get('m_shapes_e5')?.name ?? 'shapes-n-early', contestant: model('m_shapes_e5', 'folo-n'), at: t0 - 3 * DAY, skill: { fragility: 1.15, ece: 0.12, iou: 0.72, map: metric('m_shapes_e5', 0.198), selfRecall: 0.0015, labelCurve: 4.4 }, runs: 2 * MIN, speed: gpuSpeed(2.35) });

  // ---------- Fasteners val ----------
  const fast = spec('ds_fasteners');
  const fastVal = bench({
    id: 'bn_3c90', name: 'Fasteners val',
    description: 'The inspection camera over the fastener line: steady light from above, parts that tumble, overlap and lie at any angle.',
    classes: [...fast.classes], createdAt: t0 - 5 * HOUR,
    source: { kind: 'dataset', dataset_id: fast.id, split: 'val' }, sourceName: fast.name,
    images: sampleImages(valImgs(fast), 0, 'Fasteners val', 500), seed: 0,
  });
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

  // ---------- Pond fish ----------
  const pond = bench({
    id: 'bn_7a41', name: 'Pond fish', description: POND_DESCRIPTION, classes: [...POND.classes],
    createdAt: t0 - 2 * DAY, source: { kind: 'label_job', job_id: 'lb_8d02' }, sourceName: 'pond-cam',
    images: sampleImages(specBenchImgs(POND, 0, POND.splits.train, (_, i) => `pond-cam-${String(i + 1).padStart(4, '0')}.jpg`), 0, 'Pond fish', 500),
    seed: 0, plan: designPlan(POND_DESCRIPTION, 'claude', 'sonnet'),
  });
  entry(pond, { id: 'be_p201', name: 'yolo26n-pond', contestant: { kind: 'external' }, at: t0 - 2 * DAY + 3 * HOUR, skill: { map: 0.472, fragility: 1.2, fragile: { haze: 1.15, color_cast: 1.7, low_contrast: 1.2 }, ece: 0.071, iou: 0.77, selfRecall: 0.39, calibration: 'mixed' }, runs: 1500 });
  agentEntry(pond, 'be_p202', 'claude', 'sonnet', 'medium', t0 - 2 * DAY + 4 * HOUR, 18 * SEC, 'p202');
  entry(pond, { id: 'be_p203', name: 'grounding-dino-t', contestant: { kind: 'external' }, at: t0 - DAY - 2 * HOUR, scored: false, conditionsRun: ['low_light', 'low_contrast', 'haze', 'color_cast'], skill: { map: 0.33, fragility: 0.7, ece: 0, iou: 0.74, selfRecall: 0, point: { precision: 0.84, recall: 0.66 } }, runs: 1500 });
  entry(pond, { id: 'be_p204', name: 'yolo26n-pond-int8', contestant: { kind: 'external' }, at: t0 - DAY + 3 * HOUR, skill: { map: 0.418, fragility: 1.3, fragile: { haze: 1.2, color_cast: 1.6 }, ece: 0.112, iou: 0.74, selfRecall: 0 }, runs: 1500 });
  entry(pond, { id: 'be_p205', name: 'yolo26n-pond-raw', contestant: { kind: 'external' }, at: t0 - DAY + 5 * HOUR, skill: { map: 0.447, fragility: 1.2, fragile: { haze: 1.15, color_cast: 1.7 }, ece: 0, iou: 0.76, selfRecall: 0.3, calibration: 'none' }, runs: 1500 });

  // ---------- Sorting tray, night shift ----------
  const hard = spec('ds_shapes_hard');
  const tray = bench({
    id: 'bn_9f03', name: 'Sorting tray, night shift',
    description: 'Overhead camera above the sorting tray on the night shift: dim light, and motion blur from the conveyor.',
    classes: [...hard.classes], createdAt: t0 - 25 * MIN,
    source: { kind: 'dataset', dataset_id: hard.id, split: 'val' }, sourceName: hard.name,
    images: sampleImages(valImgs(hard), 7, 'Sorting tray, night shift', 200), seed: 7,
  });
  if (o.failedOnly) agentEntry(tray, 'be_t301', 'claude', 'haiku', 'medium', t0 - 10 * MIN, 18 * SEC, 't301', NOT_LOGGED_IN);

  mb.advance(t0);

  // ---------- loops ----------
  const seedLoop = (x: { id: string; name: string; teacher: MEntry; teacherModel: string; student: Model['arch']; pool: MockDatasetSpec; gens: MEntry[]; at: number; planned?: number }) => {
    const poolImages = x.pool.splits.train;
    const l: MLoop = {
      id: x.id, benchId: shapesVal.id, name: x.name, createdAt: x.at,
      config: {
        name: x.name, teacher: x.teacherModel, pool: { kind: 'dataset', dataset_id: x.pool.id, split: 'train' },
        generations: x.planned ?? x.gens.length - 1, min_confidence: null,
        student: { arch: x.student, epochs: 30, imgsz: 640, batch: null, device: 'auto', weights: null, seed: 0 },
      },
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
        return {
          generation: g, labels, run_id: g ? `run_${x.id.slice(3)}${g}` : null,
          model_id: g ? (e.contestant as { model_id: string }).model_id : x.teacherModel,
          model_name: e.name, entry_id: e.id, score: res.score.total, map50_95: res.accuracy.map50_95, ci95: [...res.accuracy.ci95],
        };
      }),
      step: null, gains: [], stopAt: null,
      end: { status: 'done', at: (x.gens.at(-1)!.end?.at ?? x.at) + 1000, error: null, hint: null }, lastEmit: 0,
    };
    if (x.planned && x.planned > x.gens.length - 1) {
      const g = x.gens.length;
      const t = x.gens.at(-1)!;
      const threshold = t.result!.self_labeling.threshold;
      const why = threshold === null
        ? noThresholdError(t.name)
        : (() => {
            const kept = poolLabels(poolImages, labelsPerImage(t.result!, t.images, threshold), `${x.id}:${g}`);
            return starvedError(t.name, kept.boxes, kept.labeled, poolImages, threshold);
          })();
      l.generations.push({ generation: g, labels: null, run_id: null, model_id: null, model_name: null, entry_id: null, score: null, map50_95: null, ci95: null });
      l.end = { status: 'failed', at: (t.end?.at ?? x.at) + 4 * SEC, error: why.error, hint: why.hint };
    }
    mb.addLoop(l);
  };

  if (models.has('m_fast_n')) {
    mb.startLoop(fastVal.id, { teacher: 'm_fast_n', pool: { kind: 'dataset', dataset_id: fast.id, split: 'train' }, generations: 2, student: { arch: 'folo-s' } }, t0 - 8 * SEC, 'bl_f3a0');
    mb.advance(t0);
  }
  if (o.loopAtGen0 && models.has('m_fast_n_f16')) {
    mb.startLoop(fastVal.id, { teacher: 'm_fast_n_f16', pool: { kind: 'dataset', dataset_id: fast.id, split: 'train' }, generations: 2 }, t0 - 20 * SEC, 'bl_g0a1');
    mb.advance(t0);
  }
  seedLoop({ id: 'bl_5h02', name: sLoop, teacher: s0, teacherModel: 'm_shapes_s', student: 'folo-s', pool: hard, gens: [s0, s1], at: t0 - 6 * DAY + 10 * MIN });
  seedLoop({ id: 'bl_07d1', name: nLoop, teacher: n0, teacherModel: 'm_shapes_n', student: 'folo-s', pool: shapes, gens: [n0, n1, n2, n3], at: t0 - 8 * DAY + 5 * MIN });
  if (models.has('m_shapes_e5'))
    seedLoop({ id: 'bl_9e40', name: loopName(e0.name), teacher: e0, teacherModel: 'm_shapes_e5', student: 'folo-n', pool: shapes, gens: [e0], planned: 2, at: t0 - 3 * DAY + 10 * MIN });
}
