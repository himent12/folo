// Mock datasets: four procedurally generated detection datasets (one with no validation split). Every image is a pure function of (dataset, index).

import type { Box, Dataset, DatasetImage, DatasetIssue, DatasetStats, Split } from '../types';
import { gauss, hash, range, rng, weighted } from './rng';
import { iou, iso } from './util';

export type Shape = 'round' | 'square' | 'long';

export interface MockDatasetSpec {
  id: string;
  name: string;
  path: string;
  format: 'yolo' | 'coco';
  classes: string[];
  classWeights: number[];
  classShape: Shape[];
  renderShapes?: readonly string[];
  splits: Record<Split, number>;
  width: number;
  height: number;
  frames?: { width: number; height: number; weight: number }[];
  meanBoxes: number;
  emptyRate: number;
  sizeRange: [number, number];
  brokenLabels: number;
  createdAgoS: number;
  style: 'shapes' | 'fasteners' | 'pond';
  seed?: number;
}

export const seedOf = (s: MockDatasetSpec): number => (s.seed !== undefined ? hash(`seed:${s.seed}`) : hash(s.id));

const shapeOf = (s: string): Shape[] => [...s].map((c) => (c === 'r' ? 'round' : c === 'l' ? 'long' : 'square'));

export const specs: MockDatasetSpec[] = [
  {
    id: 'ds_fasteners', name: 'fasteners', path: 'D:/data/fasteners', format: 'coco',
    classes: ['bolt', 'nut', 'washer', 'screw', 'spring', 'rivet', 'pin', 'bearing'],
    classWeights: [16, 18, 22, 14, 5, 11, 9, 3], classShape: shapeOf('lrrllrlr'),
    splits: { train: 1920, val: 360, test: 120 }, width: 1024, height: 768,
    meanBoxes: 6.5, emptyRate: 0.01, sizeRange: [0.07, 0.3], brokenLabels: 0,
    createdAgoS: 86400 * 6 + 3600 * 3, style: 'fasteners',
  },
  {
    id: 'ds_shapes', name: 'shapes', path: 'D:/data/shapes', format: 'yolo',
    classes: ['circle', 'square', 'triangle'], classWeights: [1, 1, 1], classShape: shapeOf('rss'),
    splits: { train: 800, val: 200, test: 0 }, width: 640, height: 640,
    meanBoxes: 4.2, emptyRate: 0.012, sizeRange: [0.08, 0.42], brokenLabels: 0,
    createdAgoS: 86400 * 13, style: 'shapes',
  },
  {
    id: 'ds_shapes_hard', name: 'shapes-hard', path: 'D:/data/shapes-hard', format: 'yolo',
    classes: ['circle', 'square', 'triangle', 'star', 'hexagon', 'cross'],
    classWeights: [10, 9, 9, 4, 6, 2], classShape: shapeOf('rsssrs'),
    splits: { train: 4000, val: 800, test: 200 }, width: 640, height: 640,
    meanBoxes: 9, emptyRate: 0.0074, sizeRange: [0.03, 0.3], brokenLabels: 3,
    createdAgoS: 86400 * 2 + 3600 * 5, style: 'shapes',
  },
  {
    id: 'ds_fasteners_mini', name: 'fasteners-mini', path: 'D:/data/fasteners-mini', format: 'yolo',
    classes: ['bolt', 'nut'], classWeights: [11, 9], classShape: shapeOf('lr'),
    splits: { train: 24, val: 0, test: 0 }, width: 1024, height: 768,
    meanBoxes: 6, emptyRate: 0, sizeRange: [0.08, 0.3], brokenLabels: 0,
    createdAgoS: 86400 * 4 + 3600 * 7, style: 'fasteners',
  },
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

/** Deterministic image at `index` with light overlap avoidance so labels stay readable. */
export function image(s: MockDatasetSpec, index: number): DatasetImage {
  const r = rng(seedOf(s) ^ Math.imul(index + 1, 2654435761));
  const { width: W, height: H } = frameOf(s, index);
  const split = splitOf(s, index);
  const sub = index - splitOffset(s, split);
  const file = `images/${split}/${String(sub).padStart(6, '0')}.${s.format === 'coco' ? 'jpg' : 'png'}`;
  const boxes: Box[] = [];
  if (r() >= s.emptyRate) {
    const n = Math.max(1, Math.round(s.meanBoxes + gauss(r) * s.meanBoxes * 0.55));
    const short = Math.min(W, H);
    const [lo, hi] = s.sizeRange;
    for (let tries = 0; boxes.length < n && tries < n * 8; tries++) {
      const cls = weighted(r, s.classWeights);
      const shape = s.classShape[cls] ?? 'square';
      const side = short * lo * Math.pow(hi / lo, r() ** 1.35);
      let w = side;
      let h = side;
      if (shape === 'long') {
        const sq = Math.sqrt(range(r, 2.4, 3.8));
        if (r() < 0.5) {
          w = side * sq;
          h = side / sq;
        } else {
          h = side * sq;
          w = side / sq;
        }
      } else if (shape === 'square') {
        w = side * range(r, 0.85, 1.15);
      }
      w = Math.min(w, W * 0.9);
      h = Math.min(h, H * 0.9);
      const x1 = range(r, 4, W - w - 4);
      const y1 = range(r, 4, H - h - 4);
      const box = { class: cls, x1, y1, x2: x1 + w, y2: y1 + h };
      if (boxes.some((b) => iou(b, box) > 0.08)) continue;
      boxes.push({ class: cls, x1: Math.round(box.x1), y1: Math.round(box.y1), x2: Math.round(box.x2), y2: Math.round(box.y2) });
    }
  }
  return { id: imageId(index), file, split, width: W, height: H, boxes };
}

const SIZE_EDGES = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1];
const PER_IMAGE_EDGES = [0, 1, 2, 4, 8, 16, 32, 64];

function bin(edges: number[], v: number): number {
  for (let i = 0; i < edges.length - 1; i++) if (v < (edges[i + 1] ?? Infinity)) return i;
  return edges.length - 2;
}

const statsCache = new WeakMap<MockDatasetSpec, DatasetStats>();
const filterCache = new WeakMap<MockDatasetSpec, Map<string, number[]>>();
const issuesCache = new WeakMap<MockDatasetSpec, DatasetIssue[]>();

export function stats(s: MockDatasetSpec): DatasetStats {
  const hit = statsCache.get(s);
  if (hit) return hit;
  const class_counts = s.classes.map(() => 0);
  const size = new Array<number>(SIZE_EDGES.length - 1).fill(0);
  const per = new Array<number>(PER_IMAGE_EDGES.length - 1).fill(0);
  let boxes = 0;
  let empty = 0;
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
  const st: DatasetStats = {
    boxes, empty_images: empty, broken_labels: s.brokenLabels, class_counts,
    box_size_hist: { edges: SIZE_EDGES, counts: size },
    boxes_per_image_hist: { edges: PER_IMAGE_EDGES, counts: per },
  };
  statsCache.set(s, st);
  return st;
}

export function toDataset(s: MockDatasetSpec, now: number, withStats: boolean): Dataset {
  return {
    id: s.id, name: s.name, path: s.path, format: s.format,
    classes: [...s.classes], created: iso(now - s.createdAgoS * 1000), splits: { ...s.splits },
    ...(withStats ? { stats: stats(s) } : {}),
  };
}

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

/** `folo dataset check` findings consistent with `stats(s)`, in dataset order. */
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
    const i = Math.floor(r() * s.splits.train);
    const [kind, msg] = BROKEN[k % BROKEN.length]!;
    const line = 1 + Math.floor(r() * 9);
    out.push({ i, issue: { kind, severity: 'error', file: labelOf(image(s, i).file), line, message: msg(line), fix: `delete line ${line}` } });
  }
  for (let k = 0; k < 2 && n > 0; k++) {
    const i = Math.floor(r() * n);
    const line = 1 + Math.floor(r() * 6);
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
