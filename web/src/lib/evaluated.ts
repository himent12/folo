// Shared evaluation provenance, split-fallback wording, and confusion-matrix threshold descriptions (docs/API.md `/eval`).
import type { Dataset, ModelEval, Split, SplitFallback } from '$lib/api/types';
import { conf, num } from '$lib/format';

export interface EvalSource { datasetId: string | null; datasetName: string | null; split: Split | null; fallback: SplitFallback | null }
export interface MatrixAt { conf: number; iou: number }
export interface Notice { title: string; why: string; text: string }

export const TRAINED_ON = 'on images the model trained on, not new ones';
export const splitWord = (s: Split): string => (s === 'val' ? 'validation' : s === 'train' ? 'training' : 'test');
export const offValidation = (s: EvalSource): boolean => !!s.fallback || (s.split !== null && s.split !== 'val');

export function evalSource(e: ModelEval): EvalSource {
  const fallback = e.split_fallback ?? null;
  return { datasetId: e.dataset_id ?? null, datasetName: e.dataset_name ?? null, split: e.split ?? (fallback ? 'train' : null), fallback };
}

export function runEvalSource(d: Pick<Dataset, 'id' | 'name' | 'splits'> | null | undefined): EvalSource | null {
  if (!d) return null;
  const empty = d.splits.val === 0;
  return { datasetId: d.id, datasetName: d.name, split: empty ? 'train' : 'val', fallback: empty ? { requested: 'val', reason: 'empty_split', message: `${d.name} has no validation images` } : null };
}

export function scoresTitle(s: EvalSource | null | undefined): string {
  if (!s || s.split === null) return 'Evaluation';
  if (s.split === 'val') return 'Validation';
  const w = splitWord(s.split);
  return `${w.charAt(0).toUpperCase()}${w.slice(1)}-split`;
}

export const matrixAt = (e: ModelEval): MatrixAt | null =>
  e.confusion_conf != null && e.confusion_iou != null && Number.isFinite(e.confusion_conf) && Number.isFinite(e.confusion_iou)
    ? { conf: e.confusion_conf, iou: e.confusion_iou } : null;

export function fallbackNotice(s: EvalSource): Notice | null {
  if (!offValidation(s)) return null;
  const used = s.split ?? 'train', title = `Evaluated on the ${splitWord(used)} split`, f = s.fallback;
  const named = !!f && f.reason === 'empty_split' && !!s.datasetName;
  const cause = !f ? 'not the validation split' : f.reason === 'empty_split' ? `${s.datasetName ?? 'this dataset'} has no ${splitWord(f.requested)} images` : `not the ${splitWord(f.requested)} split (${f.message})`;
  const rest = `${cause}${used === 'train' ? `, so these scores are ${TRAINED_ON}` : ''}.`;
  return { title, why: named ? rest : rest.charAt(0).toUpperCase() + rest.slice(1), text: `${title}: ${rest}` };
}

export const sourceShort = (s: EvalSource): string | null => {
  const parts = [s.datasetName, s.split ? `${splitWord(s.split)} split` : null].filter(Boolean);
  return parts.length ? parts.join(' · ') : null;
};
export const imagesOf = (s: EvalSource, images: number): string =>
  `${num(images)} ${s.split ? `${splitWord(s.split)} ${images === 1 ? 'image' : 'images'}` : images === 1 ? 'image' : 'images'}${s.datasetName ? ` of ${s.datasetName}` : ''}`;
export const evaluatedOn = (s: EvalSource, images: number | null): string => {
  const cnt = images === null ? '' : ` (${num(images)} ${images === 1 ? 'image' : 'images'})`;
  return s.split ? `The ${splitWord(s.split)} split of ${s.datasetName ?? "the model's dataset"}${cnt}` : `${s.datasetName ?? "The model's dataset"}, split not reported${cnt}`;
};
export const matrixAtText = (m: MatrixAt | null): string | null => (m ? `at conf ${conf(m.conf)}, IoU ${conf(m.iou)}` : null);
export const metricsLabel = (s: EvalSource): string =>
  !s.split ? 'Evaluation metrics' : s.split === 'val' ? 'Validation metrics' : `Metrics on the ${splitWord(s.split)} split`;
export const matrixCounted = (s: EvalSource, images: number, m: MatrixAt | null): string => {
  const at = matrixAtText(m);
  return at ? `Counted ${at} on ${imagesOf(s, images)}.` : `Counted on ${imagesOf(s, images)}, at thresholds this server does not report.`;
};
export const matrixVsPr = (m: MatrixAt | null, prAt: string | null): string =>
  `${m ? `A predicted box counts when its confidence is above ${conf(m.conf)}, and finds a true box when they overlap by IoU above ${conf(m.iou)}: the matrix's own thresholds.` : 'The matrix counts at its own confidence and IoU thresholds, which this server does not report.'} ${prAt ? `Precision and recall are read ${prAt}, IoU 0.50, so the diagonal can differ from the per-class recall.` : 'Validation found no useful confidence threshold at IoU 0.50.'}`;
