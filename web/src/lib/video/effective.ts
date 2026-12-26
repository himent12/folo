// Pure execution-settings compatibility checks for before/after `/api/val` effective inference reports.
import type { EffectiveInference } from '$lib/api/types';

const FLOAT_EPS = 1e-6;

function floatDiffers(a: number, b: number): boolean {
  return !(Math.abs(a - b) <= FLOAT_EPS);
}

function formatThreshold(v: number): string {
  if (!Number.isFinite(v)) return String(v);
  return Math.abs(v * 100 - Math.round(v * 100)) < 1e-6 ? v.toFixed(2) : String(v);
}

/**
 * Compares execution-affecting fields of two `POST /api/val` `EffectiveInference` payloads.
 *
 * - Both absent (`null`/`undefined`, older server without `inference_presets`): returns `[]` (compatible).
 * - Only one present: returns a mismatch notice because execution parity cannot be verified.
 * - Both present: compares every execution-affecting field (`imgsz`, `rect`, `conf`, `iou`, `max_det`,
 *   `multi_label`, `head`, `fusion`, `fusion_iou`, `score`, `nms_kind`, `nms_sigma`, `iou_alpha`,
 *   `refine_edges`) while ignoring metadata-only fields (`checkpoint_profile`, `notes`, `overrides`, `preset`).
 */
export function describeEffectiveMismatch(
  before?: EffectiveInference | null,
  after?: EffectiveInference | null,
): string[] {
  if (!before && !after) return [];
  if (!before || !after) {
    const detail = before ? 'before present, after missing' : 'before missing, after present';
    return [`Effective inference settings could not be verified across both runs (${detail}).`];
  }

  const diffs: string[] = [];
  const exact = (key: keyof EffectiveInference) => {
    if (before[key] !== after[key]) diffs.push(`Effective ${key} differs: ${before[key]} vs ${after[key]}`);
  };
  const threshold = (key: 'iou' | 'fusion_iou' | 'iou_alpha') => {
    if (floatDiffers(before[key], after[key])) {
      diffs.push(`Effective ${key} differs: ${formatThreshold(before[key])} vs ${formatThreshold(after[key])}`);
    }
  };

  exact('imgsz');
  exact('rect');
  if (floatDiffers(before.conf, after.conf)) {
    diffs.push(`Effective conf differs: ${before.conf} vs ${after.conf}`);
  }
  threshold('iou');
  exact('max_det');
  exact('multi_label');
  exact('head');
  exact('fusion');
  threshold('fusion_iou');
  exact('score');
  exact('nms_kind');
  const sigmaA = before.nms_sigma ?? null;
  const sigmaB = after.nms_sigma ?? null;
  if (sigmaA === null || sigmaB === null ? sigmaA !== sigmaB : floatDiffers(sigmaA, sigmaB)) {
    diffs.push(`Effective nms_sigma differs: ${sigmaA ?? 'none'} vs ${sigmaB ?? 'none'}`);
  }
  threshold('iou_alpha');
  exact('refine_edges');
  return diffs;
}

/** Returns true iff `before` and `after` have compatible execution-affecting `EffectiveInference` settings. */
export function effectiveSettingsMatch(
  before?: EffectiveInference | null,
  after?: EffectiveInference | null,
): boolean {
  return describeEffectiveMismatch(before, after).length === 0;
}
