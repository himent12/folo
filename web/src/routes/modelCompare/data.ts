// One comparison dataset for the screen and both reports. Saved scores and current /eval have distinct provenance.
import type { ClassMetrics, Model, ModelEval } from '$lib/api/types';
import { isFolo2Arch } from '$lib/arch';
import { evalSource, splitWord } from '$lib/evaluated';
import { bytes, compact, count, num } from '$lib/format';
import { groupLabel, rankKey, type ModelChoice } from '$lib/scoreSummary';
import { finite } from '../routeUi';

export type Choice = ModelChoice<Model>;
export type Ap = 'map50_95' | 'map50';
export interface Column {
  choice: Choice;
  report?: ModelEval;
  failure?: string;
  revision?: string;
}
export interface ScoreRow { label: string; values: (number | null)[]; threshold?: boolean; comparable?: boolean[]; }
export interface DetailRow { label: string; values: (string | null)[]; csvLabel?: string; raw?: (number | null)[]; }

/** Preserve the URL order, preferring a comparable pair (or peer for a seeded baseline) for open slots. */
export function pickModels(choices: Choice[], requested: string[]): Choice[] {
  const byId = new Map(choices.map((c) => [c.model.id, c]));
  const selected: Choice[] = [];
  for (const id of new Set(requested)) {
    const c = byId.get(id);
    if (c) selected.push(c);
    if (selected.length === 4) break;
  }
  if (selected.length >= 2 || choices.length < 2) return selected;
  const key = (c: Choice) => rankKey(c.ctx);
  if (!selected.length) {
    // modelChoices puts ranked groups first, highest mAP first within each group.
    const pair = choices.findIndex((c, i) => key(c) && choices[i + 1] && key(c) === key(choices[i + 1]!));
    if (pair !== -1) return choices.slice(pair, pair + 2);
  } else {
    const baseline = selected[0]!;
    const peer = choices.find((c) => c !== baseline && key(c) && key(c) === key(baseline));
    if (peer) return [baseline, peer];
  }
  const score = (c: Choice) => finite(c.model.metrics?.map50_95) ?? -1;
  return [...selected, ...choices.filter((c) => c !== selected[0]).sort((a, b) => score(b) - score(a))].slice(0, 2);
}

/** Signed delta, suppressing negative zero at the displayed precision. */
export function difference(row: ScoreRow, slot: number): number | null {
  const base = row.values[0], v = row.values[slot];
  return !slot || v == null || base == null || row.comparable?.[slot] === false ? null : v - base;
}
export function delta(row: ScoreRow, slot: number): number | null {
  const d = difference(row, slot);
  return d === null ? null : Number(d.toFixed(3)) || 0;
}
export const signed = (n: number) => `${n > 0 ? '+' : ''}${num(n, 3)}`;

function currentSet(c: Column) {
  if (!c.report) return { label: c.failure ?? 'Evaluating…', key: null, train: false };
  const s = evalSource(c.report);
  const id = s.datasetId?.trim(), split = s.split;
  const label = [s.datasetName?.trim() || id || 'Unknown dataset', split ? `${splitWord(split)} split` : 'split unknown', count(c.report.images, 'image')];
  return {
    label: label.join(' · '),
    key: id && split ? `${id}:${split}` : null,
    train: split === 'train' || !!s.fallback,
  };
}

function alignClasses(columns: Column[], comparable: boolean[]) {
  const names = new Set<string>();
  let ambiguous = false;
  const cells = columns.map(({ choice, report }) => {
    const map = new Map<string, ClassMetrics | null>();
    // Validation omits classes without ground truth. A name can be ambiguous
    // even if it appears only once in the sparse evaluation.
    const counts = new Map<string, number>();
    for (const name of choice.model.classes) counts.set(name, (counts.get(name) ?? 0) + 1);
    for (const row of report?.per_class ?? []) {
      const name = choice.model.classes[row.class];
      if (!name?.trim()) { ambiguous = true; continue; }
      names.add(name);
      if (counts.get(name) !== 1 || map.has(name)) { ambiguous = true; map.set(name, null); }
      else map.set(name, row);
    }
    return map;
  });
  const rows = (key: Ap): ScoreRow[] => [...names].map((label) => ({
    label, values: cells.map((m) => finite(m.get(label)?.[key])),
    ...(comparable.every(Boolean) ? {} : { comparable }),
  }));
  return { map50_95: rows('map50_95'), map50: rows('map50'), ambiguous };
}

/** Compare only matching, verified run scores directionally. Imported file headers never inherit local /eval scores. */
export function comparison(columns: Column[], units: 'binary' | 'metric') {
  const models = columns.map((c) => c.choice.model), contexts = columns.map((c) => c.choice.ctx);
  const sets = columns.map(currentSet), savedKeys = contexts.map(rankKey);
  const pending = columns.some((c) => !c.report && !c.failure);
  // Class names alone are insufficient evidence. In particular, sparse YOLO
  // dictionaries can give unrelated labels the same generated “class1” name.
  const base = columns[0], first = sets[0];
  const comparable = columns.map((c, i) => !i || !!(base?.revision && base.revision === c.revision
    && first?.key && first.key === sets[i]?.key && c.report?.images === base.report?.images));
  const classes = alignClasses(columns, comparable);
  const notes: string[] = [];
  const mixed = (keys: (string | null)[]) => new Set(keys.filter(Boolean)).size > 1;
  if (mixed(savedKeys) || mixed(sets.map((s) => s.key))) notes.push('The models use different datasets or splits.');
  if (contexts.some((c) => c.kind !== 'run')) notes.push('Imported or published scores may come from different data than the current evaluation.');
  if (sets.some((s) => s.train) || contexts.some((c) => c.split === 'train')) notes.push('Training scores measure fit on images the model trained on.');
  if (columns.some((c, i) => c.failure || (c.report && !sets[i]!.key) ||
      (c.choice.ctx.kind === 'run' && (!savedKeys[i] || (c.report && sets[i]!.key !== savedKeys[i])))))
    notes.push('Some datasets or splits could not be verified.');
  if (base?.report && columns.some((c, i) => c.report && !comparable[i]))
    notes.push('Per-class differences require the same dataset revision, split and image count.');
  if (classes.ambiguous) notes.push('Missing or duplicate class names prevent some AP comparisons.');
  if (notes.length) notes.push('Use the differences as a guide only.');

  const scores: ScoreRow[] = ([
    ['mAP50-95', 'map50_95'], ['mAP50', 'map50'], ['Precision', 'precision'], ['Recall', 'recall'], ['Best F1 confidence', 'best_f1_conf'],
  ] as const).map(([label, key]) => ({
    label, threshold: key === 'best_f1_conf',
    values: models.map(({ metrics: m }) => {
      if (key === 'best_f1_conf' && m && !(m.precision > 0 || m.recall > 0)) return null;
      return finite(m?.[key]);
    }),
  }));
  const numeric = (label: string, field: 'imgsz' | 'params' | 'flops_g' | 'bytes', fmt: (n: number) => string, csvLabel = label): DetailRow => {
    const raw = models.map((m) => finite(m[field]));
    return { label, raw, csvLabel, values: raw.map((n) => n === null ? null : fmt(n)) };
  };
  const details: DetailRow[] = [
    { label: 'Architecture', values: models.map((m) => m.arch) },
    { label: 'Family', values: models.map((m) => isFolo2Arch(m.arch) ? 'FOLO v2' : 'FOLO v1') },
    numeric('Input size', 'imgsz', (n) => `${n} px`, 'Input size (px)'),
    { label: 'Head', values: models.map((m) => m.head === 'o2o' ? 'End-to-end (o2o)' : 'NMS (o2m)') },
    numeric('Parameters', 'params', compact),
    numeric('Compute', 'flops_g', (n) => `${num(n, 1)} GFLOPs`, 'Compute (GFLOPs)'),
    numeric('File size', 'bytes', (n) => bytes(n, units), 'File size (bytes)'),
  ];
  return {
    models, names: columns.map((c) => c.choice.short), pending, caution: notes.join(' '),
    // Historical split counts aren't stored on the run. Today's split only helps pick a pair.
    saved: contexts.map((c) => c.kind === 'run' && c.split ? `${c.datasetName ?? c.datasetId} · split unverified` : groupLabel(c)),
    current: sets.map((s) => s.label), scores, classes, details,
  };
}

export type Comparison = ReturnType<typeof comparison>;
