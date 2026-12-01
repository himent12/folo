// Shared evaluation provenance, split-fallback wording, and confusion-matrix threshold descriptions (docs/API.md `/eval`).

import type { Dataset, ModelEval, Split, SplitFallback } from '$lib/api/types';
import { conf, num } from '$lib/format';

export interface EvalSource {
  datasetId: string | null;
  datasetName: string | null;
  /** Split actually evaluated, or null when unreported (never assumed to be `val`). */
  split: Split | null;
  fallback: SplitFallback | null;
}

/** Confusion matrix thresholds: prediction confidence and match IoU. */
export interface MatrixAt {
  conf: number;
  iou: number;
}

/** Extracts evaluation provenance from a `ModelEval` response. */
export function evalSource(e: ModelEval): EvalSource {
  const fallback = e.split_fallback ?? null;
  return {
    datasetId: e.dataset_id ?? null,
    datasetName: e.dataset_name ?? null,
    split: e.split ?? (fallback ? 'train' : null),
    fallback,
  };
}

/** Evaluation provenance for a training run's per-epoch scores (falls back to `train` when `val === 0`). */
export function runEvalSource(d: Pick<Dataset, 'id' | 'name' | 'splits'> | null | undefined): EvalSource | null {
  if (!d) return null;
  const empty = d.splits.val === 0;
  return {
    datasetId: d.id,
    datasetName: d.name,
    split: empty ? 'train' : 'val',
    fallback: empty ? { requested: 'val', reason: 'empty_split', message: `${d.name} has no validation images` } : null,
  };
}

/** Score section title prefix ("Validation", "Training-split", "Test-split", or "Evaluation" when unknown). */
export function scoresTitle(s: EvalSource | null | undefined): string {
  if (!s || s.split === null) return 'Evaluation';
  if (s.split === 'val') return 'Validation';
  const w = splitWord(s.split);
  return `${w.charAt(0).toUpperCase()}${w.slice(1)}-split`;
}

/** Confusion matrix thresholds from `ModelEval`, or null when unreported. */
export function matrixAt(e: ModelEval): MatrixAt | null {
  const { confusion_conf: c, confusion_iou: i } = e;
  return c != null && i != null && Number.isFinite(c) && Number.isFinite(i) ? { conf: c, iou: i } : null;
}

/** A split as people say it: "validation", "training", "test". */
export const splitWord = (s: Split): string => (s === 'val' ? 'validation' : s === 'train' ? 'training' : 'test');

/** Shared wording for why training-split numbers are not held-out validation numbers. */
export const TRAINED_ON = 'on images the model trained on, not new ones';

/** Whether the numbers are not on the validation split. */
export const offValidation = (s: EvalSource): boolean => !!s.fallback || (s.split !== null && s.split !== 'val');

export interface Notice {
  title: string;
  why: string;
  text: string;
}

/** Notice shown when evaluation ran off the validation split; null on validation or unknown split. */
export function fallbackNotice(s: EvalSource): Notice | null {
  if (!offValidation(s)) return null;
  const used = s.split ?? 'train';
  const title = `Evaluated on the ${splitWord(used)} split`;
  const f = s.fallback;
  const named = !!f && f.reason === 'empty_split' && !!s.datasetName;
  const cause = !f
    ? 'not the validation split'
    : f.reason === 'empty_split'
      ? `${s.datasetName ?? 'this dataset'} has no ${splitWord(f.requested)} images`
      : `not the ${splitWord(f.requested)} split (${f.message})`;
  const rest = `${cause}${used === 'train' ? `, so these scores are ${TRAINED_ON}` : ''}.`;
  const why = named ? rest : rest.charAt(0).toUpperCase() + rest.slice(1);
  return { title, why, text: `${title}: ${rest}` };
}

/** Panel qualifier ("fasteners · validation split"), or null when neither dataset nor split is reported. */
export function sourceShort(s: EvalSource): string | null {
  const parts = [s.datasetName, s.split ? `${splitWord(s.split)} split` : null].filter(Boolean);
  return parts.length ? parts.join(' · ') : null;
}

/** Counted images phrase ("360 validation images of fasteners", "500 images"). */
export function imagesOf(s: EvalSource, images: number): string {
  const noun = images === 1 ? 'image' : 'images';
  return `${num(images)} ${s.split ? `${splitWord(s.split)} ${noun}` : noun}${s.datasetName ? ` of ${s.datasetName}` : ''}`;
}

/** Sentence lead describing what was evaluated ("The validation split of fasteners (360 images)"). */
export function evaluatedOn(s: EvalSource, images: number | null): string {
  const count = images === null ? '' : ` (${num(images)} ${images === 1 ? 'image' : 'images'})`;
  return s.split
    ? `The ${splitWord(s.split)} split of ${s.datasetName ?? "the model's dataset"}${count}`
    : `${s.datasetName ?? "The model's dataset"}, split not reported${count}`;
}

/** Matrix thresholds text ("at conf 0.25, IoU 0.45"), or null when unreported. */
export const matrixAtText = (m: MatrixAt | null): string | null => (m ? `at conf ${conf(m.conf)}, IoU ${conf(m.iou)}` : null);

/** Accessible name for headline metrics ("Validation metrics", etc.). */
export const metricsLabel = (s: EvalSource): string =>
  !s.split ? 'Evaluation metrics' : s.split === 'val' ? 'Validation metrics' : `Metrics on the ${splitWord(s.split)} split`;

/** One-sentence summary of what the confusion matrix counted. */
export function matrixCounted(s: EvalSource, images: number, m: MatrixAt | null): string {
  const at = matrixAtText(m);
  return at ? `Counted ${at} on ${imagesOf(s, images)}.` : `Counted on ${imagesOf(s, images)}, at thresholds this server does not report.`;
}

/** Explains how confusion-matrix thresholds differ from precision/recall's (`prAt`). */
export function matrixVsPr(m: MatrixAt | null, prAt: string): string {
  const own = m
    ? `A predicted box counts when its confidence is above ${conf(m.conf)}, and finds a true box when they overlap by IoU above ${conf(m.iou)}: the matrix's own thresholds.`
    : 'The matrix counts at its own confidence and IoU thresholds, which this server does not report.';
  return `${own} Precision and recall are read ${prAt}, IoU 0.50, so the diagonal can differ from the per-class recall.`;
}
