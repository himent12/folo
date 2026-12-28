// Pure execution-settings compatibility checks for before/after `/api/val` effective inference reports.
import type { EffectiveInference } from '$lib/api/types';

const floatDiffers = (a: number, b: number) => !(Math.abs(a - b) <= 1e-6);
const fmtThresh = (v: number) => (!Number.isFinite(v) ? String(v) : Math.abs(v * 100 - Math.round(v * 100)) < 1e-6 ? v.toFixed(2) : String(v));

const EXACT_KEYS: readonly (keyof EffectiveInference)[] = ['imgsz', 'rect', 'max_det', 'multi_label', 'head', 'fusion', 'score', 'nms_kind', 'refine_edges'];
const THRESH_KEYS = ['iou', 'fusion_iou', 'iou_alpha'] as const;

/** Compares execution-affecting fields of two `POST /api/val` `EffectiveInference` payloads, ignoring metadata-only fields. */
export function describeEffectiveMismatch(before?: EffectiveInference | null, after?: EffectiveInference | null): string[] {
  if (!before && !after) return [];
  if (!before || !after) return [`Effective inference settings could not be verified across both runs (${before ? 'before present, after missing' : 'before missing, after present'}).`];

  const diffs: string[] = [];
  const exact = (k: keyof EffectiveInference) => { if (before[k] !== after[k]) diffs.push(`Effective ${k} differs: ${before[k]} vs ${after[k]}`); };
  const thresh = (k: (typeof THRESH_KEYS)[number]) => { if (floatDiffers(before[k], after[k])) diffs.push(`Effective ${k} differs: ${fmtThresh(before[k])} vs ${fmtThresh(after[k])}`); };
  for (const k of EXACT_KEYS.slice(0, 2)) exact(k);
  if (floatDiffers(before.conf, after.conf)) diffs.push(`Effective conf differs: ${before.conf} vs ${after.conf}`);
  thresh('iou');
  for (const k of EXACT_KEYS.slice(2, 6)) exact(k);
  thresh('fusion_iou');
  for (const k of EXACT_KEYS.slice(6, 8)) exact(k);
  const [sigmaA, sigmaB] = [before.nms_sigma ?? null, after.nms_sigma ?? null];
  if (sigmaA === null || sigmaB === null ? sigmaA !== sigmaB : floatDiffers(sigmaA, sigmaB)) diffs.push(`Effective nms_sigma differs: ${sigmaA ?? 'none'} vs ${sigmaB ?? 'none'}`);
  thresh('iou_alpha');
  exact('refine_edges');
  return diffs;
}

/** Returns true iff `before` and `after` have compatible execution-affecting `EffectiveInference` settings. */
export const effectiveSettingsMatch = (before?: EffectiveInference | null, after?: EffectiveInference | null): boolean =>
  describeEffectiveMismatch(before, after).length === 0;
