// Mock datasets (procedural images, stats, issues) and deterministic model evaluation synthesis (PR curves + confusion matrix).
import type { Box, ClassMetrics, Dataset, DatasetImage, DatasetIssue, DatasetStats, ModelEval, ModelMetrics, Split } from '../types';
import { gauss, hash, range, rng, weighted } from './rng';
import { clamp, iou, iso, mean, r4 } from './util';

export type Shape = 'round' | 'square' | 'long';
export interface MockDatasetSpec {
  id: string; name: string; path: string; format: 'yolo' | 'coco'; classes: string[]; classWeights: number[];
  classShape: Shape[]; renderShapes?: readonly string[]; splits: Record<Split, number>; width: number; height: number;
  frames?: { width: number; height: number; weight: number }[]; meanBoxes: number; emptyRate: number;
  sizeRange: [number, number]; brokenLabels: number; createdAgoS: number; style: 'shapes' | 'fasteners' | 'pond'; seed?: number;
}

export const seedOf = (s: MockDatasetSpec): number => (s.seed !== undefined ? hash(`seed:${s.seed}`) : hash(s.id));
const shapeOf = (s: string): Shape[] => [...s].map((c) => (c === 'r' ? 'round' : c === 'l' ? 'long' : 'square'));

export const specs: MockDatasetSpec[] = [
  { id: 'ds_fasteners', name: 'fasteners', path: 'D:/data/fasteners', format: 'coco', classes: ['bolt', 'nut', 'washer', 'screw', 'spring', 'rivet', 'pin', 'bearing'], classWeights: [16, 18, 22, 14, 5, 11, 9, 3], classShape: shapeOf('lrrllrlr'), splits: { train: 1920, val: 360, test: 120 }, width: 1024, height: 768, meanBoxes: 6.5, emptyRate: 0.01, sizeRange: [0.07, 0.3], brokenLabels: 0, createdAgoS: 86400 * 6 + 3600 * 3, style: 'fasteners' },
  { id: 'ds_shapes', name: 'shapes', path: 'D:/data/shapes', format: 'yolo', classes: ['circle', 'square', 'triangle'], classWeights: [1, 1, 1], classShape: shapeOf('rss'), splits: { train: 800, val: 200, test: 0 }, width: 640, height: 640, meanBoxes: 4.2, emptyRate: 0.012, sizeRange: [0.08, 0.42], brokenLabels: 0, createdAgoS: 86400 * 13, style: 'shapes' },
  { id: 'ds_shapes_hard', name: 'shapes-hard', path: 'D:/data/shapes-hard', format: 'yolo', classes: ['circle', 'square', 'triangle', 'star', 'hexagon', 'cross'], classWeights: [10, 9, 9, 4, 6, 2], classShape: shapeOf('rsssrs'), splits: { train: 4000, val: 800, test: 200 }, width: 640, height: 640, meanBoxes: 9, emptyRate: 0.0074, sizeRange: [0.03, 0.3], brokenLabels: 3, createdAgoS: 86400 * 2 + 3600 * 5, style: 'shapes' },
  { id: 'ds_fasteners_mini', name: 'fasteners-mini', path: 'D:/data/fasteners-mini', format: 'yolo', classes: ['bolt', 'nut'], classWeights: [11, 9], classShape: shapeOf('lr'), splits: { train: 24, val: 0, test: 0 }, width: 1024, height: 768, meanBoxes: 6, emptyRate: 0, sizeRange: [0.08, 0.3], brokenLabels: 0, createdAgoS: 86400 * 4 + 3600 * 7, style: 'fasteners' },
];

export const total = (s: MockDatasetSpec) => s.splits.train + s.splits.val + s.splits.test;
export const splitOffset = (s: MockDatasetSpec, split: Split) => (split === 'train' ? 0 : split === 'val' ? s.splits.train : s.splits.train + s.splits.val);
export const splitOf = (s: MockDatasetSpec, index: number): Split => (index < s.splits.train ? 'train' : index < s.splits.train + s.splits.val ? 'val' : 'test');
export const imageId = (index: number) => `img_${String(index).padStart(6, '0')}`;
export const imageIndex = (id: string) => Number.parseInt(id.replace(/^img_/, ''), 10);

export function frameOf(s: MockDatasetSpec, index: number): { width: number; height: number } {
  if (!s.frames?.length) return { width: s.width, height: s.height };
  const f = s.frames[weighted(rng(seedOf(s) ^ hash(`frame:${index}`)), s.frames.map((x) => x.weight))]!;
  return { width: f.width, height: f.height };
}

export function image(s: MockDatasetSpec, index: number): DatasetImage {
  const r = rng(seedOf(s) ^ Math.imul(index + 1, 2654435761));
  const { width: W, height: H } = frameOf(s, index);
  const split = splitOf(s, index);
  const file = `images/${split}/${String(index - splitOffset(s, split)).padStart(6, '0')}.${s.format === 'coco' ? 'jpg' : 'png'}`;
  const boxes: Box[] = [];
  if (r() >= s.emptyRate) {
    const n = Math.max(1, Math.round(s.meanBoxes + gauss(r) * s.meanBoxes * 0.55));
    const [short, [lo, hi]] = [Math.min(W, H), s.sizeRange];
    for (let tries = 0; boxes.length < n && tries < n * 8; tries++) {
      const cls = weighted(r, s.classWeights);
      const shape = s.classShape[cls] ?? 'square';
      const side = short * lo * Math.pow(hi / lo, r() ** 1.35);
      let [w, h] = [side, side];
      if (shape === 'long') { const sq = Math.sqrt(range(r, 2.4, 3.8)); [w, h] = r() < 0.5 ? [side * sq, side / sq] : [side / sq, side * sq]; }
      else if (shape === 'square') w = side * range(r, 0.85, 1.15);
      w = Math.min(w, W * 0.9);
      h = Math.min(h, H * 0.9);
      const [x1, y1] = [range(r, 4, W - w - 4), range(r, 4, H - h - 4)];
      const box = { class: cls, x1, y1, x2: x1 + w, y2: y1 + h };
      if (!boxes.some((b) => iou(b, box) > 0.08)) boxes.push({ class: cls, x1: Math.round(box.x1), y1: Math.round(box.y1), x2: Math.round(box.x2), y2: Math.round(box.y2) });
    }
  }
  return { id: imageId(index), file, split, width: W, height: H, boxes };
}

const SIZE_EDGES = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1];
const PER_IMAGE_EDGES = [0, 1, 2, 4, 8, 16, 32, 64];
const bin = (edges: number[], v: number) => { for (let i = 0; i < edges.length - 1; i++) if (v < (edges[i + 1] ?? Infinity)) return i; return edges.length - 2; };

const statsCache = new WeakMap<MockDatasetSpec, DatasetStats>();
const filterCache = new WeakMap<MockDatasetSpec, Map<string, number[]>>();
const issuesCache = new WeakMap<MockDatasetSpec, DatasetIssue[]>();

export function stats(s: MockDatasetSpec): DatasetStats {
  const hit = statsCache.get(s);
  if (hit) return hit;
  const class_counts = s.classes.map(() => 0);
  const size = new Array<number>(SIZE_EDGES.length - 1).fill(0);
  const per = new Array<number>(PER_IMAGE_EDGES.length - 1).fill(0);
  let [boxes, empty] = [0, 0];
  for (let i = 0; i < total(s); i++) {
    const img = image(s, i);
    const area = img.width * img.height;
    if (img.boxes.length === 0) empty++;
    per[bin(PER_IMAGE_EDGES, img.boxes.length)]!++;
    for (const b of img.boxes) {
      boxes++;
      class_counts[b.class]!++;
      size[bin(SIZE_EDGES, Math.sqrt(((b.x2 - b.x1) * (b.y2 - b.y1)) / area))]!++;
    }
  }
  const st: DatasetStats = { boxes, empty_images: empty, broken_labels: s.brokenLabels, class_counts, box_size_hist: { edges: SIZE_EDGES, counts: size }, boxes_per_image_hist: { edges: PER_IMAGE_EDGES, counts: per } };
  statsCache.set(s, st);
  return st;
}

export const toDataset = (s: MockDatasetSpec, now: number, withStats: boolean): Dataset => ({
  id: s.id, name: s.name, path: s.path, format: s.format, classes: [...s.classes],
  created: iso(now - s.createdAgoS * 1000), splits: { ...s.splits }, ...(withStats ? { stats: stats(s) } : {}),
});

export function indices(s: MockDatasetSpec, split: Split | undefined, cls: number | undefined): number[] | null {
  if (split === undefined && cls === undefined) return null;
  const key = `${split ?? ''}|${cls ?? ''}`;
  let byKey = filterCache.get(s);
  if (!byKey) filterCache.set(s, (byKey = new Map()));
  const hit = byKey.get(key);
  if (hit) return hit;
  const out: number[] = [];
  const lo = split ? splitOffset(s, split) : 0;
  const hi = split ? lo + s.splits[split] : total(s);
  for (let i = lo; i < hi; i++) if (cls === undefined || image(s, i).boxes.some((b) => b.class === cls)) out.push(i);
  byKey.set(key, out);
  return out;
}

export function issues(s: MockDatasetSpec): DatasetIssue[] {
  const hit = issuesCache.get(s);
  if (hit) return hit;
  const r = rng(seedOf(s) ^ 0x51ed);
  const n = total(s);
  const labelOf = (file: string) => file.replace(/^images\//, 'labels/').replace(/\.[a-z]+$/, '.txt');
  const out: { i: number; issue: DatasetIssue }[] = [];
  const BROKEN: [DatasetIssue['kind'], (l: number) => string][] = [
    ['broken_label', (l) => `line ${l}: expected 5 values (class cx cy w h), found 4`],
    ['class_overflow', () => `class id ${s.classes.length + 2} is out of range (${s.classes.length} classes)`],
    ['out_of_range_box', () => 'cx 412.0 is outside [0, 1]: pixel coordinates instead of normalised'],
  ];
  for (let k = 0; k < s.brokenLabels; k++) {
    const [i, [kind, msg], line] = [Math.floor(r() * s.splits.train), BROKEN[k % BROKEN.length]!, 1 + Math.floor(r() * 9)];
    out.push({ i, issue: { kind, severity: 'error', file: labelOf(image(s, i).file), line, message: msg(line), fix: `delete line ${line}` } });
  }
  for (let k = 0; k < 2 && n > 0; k++) {
    const [i, line] = [Math.floor(r() * n), 1 + Math.floor(r() * 6)];
    out.push({ i, issue: { kind: 'clipped_box', severity: 'warning', file: labelOf(image(s, i).file), line, message: 'box extends 0.004 past the right edge; clipped on load', fix: `clip the box on line ${line} to the image` } });
  }
  if (n > 2) {
    const a = Math.floor(r() * (n - 1));
    const b = Math.min(n - 1, a + 1 + Math.floor(r() * (n - a - 1)));
    out.push({ i: b, issue: { kind: 'duplicate_image', severity: 'warning', file: image(s, b).file, line: null, message: `same bytes as ${image(s, a).file}`, fix: `remove this copy (and its label file); keep ${image(s, a).file}` } });
  }
  for (let i = 0; i < n; i++) {
    const img = image(s, i);
    if (img.boxes.length === 0) out.push({ i, issue: { kind: 'empty_image', severity: 'info', file: img.file, line: null, message: 'no boxes (a background image)' } });
  }
  const list = out.sort((x, y) => x.i - y.i).map((o) => o.issue);
  issuesCache.set(s, list);
  return list;
}

// ---------- Deterministic evaluation synthesis ----------
export interface ClassEvaluation { class: number; ap50: number; ap50_95: number; precision: number; recall: number; instances: number; }
export interface Evaluation { perClass: ClassEvaluation[]; curves: { x: number; y: number }[][]; mean: { x: number; y: number }[]; confusion: number[][]; }
export interface EvaluationInput { seed: string; classes: readonly string[]; metrics: ModelMetrics | null; perClass?: readonly ClassMetrics[] | null; instances?: readonly number[] | null; }

const LOOKALIKES = [
  ['bolt', 'screw', 'pin', 'rivet'], ['nut', 'washer', 'bearing'], ['circle', 'hexagon'],
  ['square', 'triangle', 'star', 'cross'], ['car', 'truck', 'bus', 'train'], ['bicycle', 'motorcycle'],
  ['cat', 'dog', 'teddy bear'], ['horse', 'cow', 'sheep', 'elephant'], ['cup', 'bowl', 'wine glass', 'vase', 'bottle'],
  ['chair', 'couch', 'bench', 'bed'], ['laptop', 'tv', 'keyboard', 'cell phone', 'remote'],
  ['handbag', 'backpack', 'suitcase'], ['orange', 'apple', 'banana', 'donut', 'cake'],
];
const GRID = 100;

function prCurve(ap: number, recall: number, r: () => number): number[] {
  const pmax = clamp(0.985 + (r() - 0.5) * 0.02, 0.9, 1);
  const rmax = Math.max(clamp(recall + (1 - recall) * (0.35 + r() * 0.3), 0.05, 0.995), Math.min(0.999, ap / (0.97 * pmax)));
  const s = clamp(1.2 * (1 - clamp(ap / (pmax * rmax), 0.02, 0.97)), 0.02, 0.3) * (0.7 + 0.6 * r());
  const wiggle = Array.from({ length: GRID + 1 }, (_, i) => 1 + (r() - 0.5) * 0.03 * Math.sin((i / GRID) * Math.PI));
  const curve = (k: number, lift: number) => {
    const p = wiggle.map((w, i) => {
      const t = i / GRID / rmax;
      const y = t > 1 ? 0 : clamp(pmax * (1 - s * t) * (1 - t ** k) * w, 0, 1);
      return y + (1 - y) * lift;
    });
    for (let i = GRID - 1; i >= 0; i--) p[i] = Math.max(p[i]!, p[i + 1]!);
    return p.map(r4);
  };
  const solve = (f: (v: number) => number[], lo: number, hi: number, geometric: boolean) => {
    for (let i = 0; i < 80; i++) {
      const mid = geometric ? Math.sqrt(lo * hi) : (lo + hi) / 2;
      if (mean(f(mid)) < ap) lo = mid; else hi = mid;
    }
    return f(hi);
  };
  const K_MAX = 1e4;
  return mean(curve(K_MAX, 0)) >= ap ? solve((k) => curve(k, 0), 1e-4, K_MAX, true) : solve((l) => curve(K_MAX, l), 0, 1, false);
}

export function area(curve: { x: number; y: number }[]): number {
  let s = 0;
  for (let i = 1; i < curve.length; i++) s += ((curve[i]!.x - curve[i - 1]!.x) * (curve[i]!.y + curve[i - 1]!.y)) / 2;
  return s;
}

export function synthEvaluation(input: EvaluationInput): Evaluation {
  const [n, seed] = [input.classes.length, hash(input.seed)];
  const m = input.metrics ?? { map50: 0.5, map50_95: 0.35, precision: 0.6, recall: 0.5 };
  let perClass: Omit<ClassEvaluation, 'instances'>[];
  if (input.perClass && input.perClass.length === n) {
    perClass = input.perClass.map((c) => ({ class: c.class, ap50: c.map50, ap50_95: c.map50_95, precision: c.precision, recall: c.recall }));
  } else {
    const r = rng(seed + 17);
    const raw = Array.from({ length: n }, () => (r() + r() + r() - 1.5) * 0.28);
    const dev = raw.map((d) => d - mean(raw));
    const up = Math.min((0.995 - m.map50) / m.map50, (0.98 - m.map50_95) / m.map50_95);
    const down = Math.min(1 - 0.02 / m.map50, 1 - 0.01 / m.map50_95);
    const room = dev.reduce((k, d) => (d > 0 ? Math.min(k, up / d) : d < 0 ? Math.min(k, down / -d) : k), 1);
    perClass = dev.map((d, c) => {
      const e = 1 + room * d;
      return {
        class: c, ap50: r4(m.map50 * e), ap50_95: r4(m.map50_95 * e),
        precision: r4(clamp(m.precision * (0.6 + 0.4 * e) + (r() - 0.5) * 0.03, 0.05, 0.995)),
        recall: r4(clamp(m.recall * (0.55 + 0.45 * e) + (r() - 0.5) * 0.03, 0.05, 0.99)),
      };
    });
  }
  const rInst = rng(seed + 29);
  const instances = Array.from({ length: n }, (_, c) => {
    const given = input.instances?.[c];
    return given !== undefined ? Math.max(0, Math.round(given)) : Math.round(((n > 20 ? 2600 : 600) / (1 + c * (n > 20 ? 0.18 : 0.12))) * (0.7 + 0.6 * rInst()));
  });
  const curves = perClass.map((c, i) => prCurve(c.ap50, c.recall, rng(seed + 101 + i * 7919)).map((y, j) => ({ x: j / GRID, y })));
  const meanCurve = Array.from({ length: GRID + 1 }, (_, i) => ({ x: i / GRID, y: r4(mean(curves.map((cv) => cv[i]!.y))) }));
  const confusion = Array.from({ length: n + 1 }, () => new Array<number>(n + 1).fill(0));
  const r = rng(seed + 43);
  const groups = input.classes.map((name) => LOOKALIKES.findIndex((g) => g.includes(name)));
  for (let t = 0; t < n; t++) {
    const tp = Math.round(instances[t]! * perClass[t]!.recall);
    confusion[t]![t] = tp;
    const missed = instances[t]! - tp;
    const weights = input.classes.map((_, p) => (p === t ? 0 : groups[t]! >= 0 && groups[t] === groups[p] ? 1 + r() : r() < 2.5 / Math.max(2, n) ? 0.25 * r() : 0));
    const wsum = weights.reduce((a, b) => a + b, 0);
    const share = wsum > 0 ? (groups[t]! >= 0 ? 0.42 : 0.18) : 0;
    let confused = 0;
    if (wsum > 0) for (let p = 0; p < n; p++) if (p !== t) { const k = Math.round((missed * share * weights[p]!) / wsum); confusion[t]![p] = k; confused += k; }
    confusion[t]![n] = Math.max(0, missed - confused);
  }
  for (let p = 0; p < n; p++) {
    let [predicted, wrongClass] = [0, 0];
    for (let t = 0; t < n; t++) { predicted += confusion[t]![p]!; if (t !== p) wrongClass += confusion[t]![p]!; }
    const prec = perClass[p]!.precision;
    confusion[n]![p] = Math.max(0, Math.round((predicted * (1 - prec)) / Math.max(0.05, prec)) - wrongClass);
  }
  return { perClass: perClass.map((c, i) => ({ ...c, instances: instances[i]! })), curves, mean: meanCurve, confusion };
}

export function toModelEval(ev: Evaluation, images: number): ModelEval {
  const pr = ev.curves.map((curve, c) => {
    const precision = curve.map((p) => p.y);
    for (let i = precision.length - 2; i >= 0; i--) precision[i] = Math.max(precision[i]!, precision[i + 1]!);
    const rounded = precision.map(r4);
    return { class: c, recall: curve.map((p) => p.x), precision: rounded, ap50: r4(mean(rounded)) };
  });
  return {
    pr,
    confusion: ev.confusion.map((row, r) => row.map((v, c) => (r === row.length - 1 && c === row.length - 1 ? 0 : Math.round(v)))),
    per_class: ev.perClass.map((c) => ({ class: c.class, map50: pr[c.class]?.ap50 ?? c.ap50, map50_95: c.ap50_95, precision: c.precision, recall: c.recall })),
    images,
  };
}
