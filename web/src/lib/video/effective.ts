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

function normalizeSigma(v: number | null | undefined): number | null {
  return v === null || v === undefined ? null : v;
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
  if (before.imgsz !== after.imgsz) {
    diffs.push(`Effective imgsz differs: ${before.imgsz} vs ${after.imgsz}`);
  }
  if (before.rect !== after.rect) {
    diffs.push(`Effective rect differs: ${before.rect} vs ${after.rect}`);
  }
  if (floatDiffers(before.conf, after.conf)) {
    diffs.push(`Effective conf differs: ${before.conf} vs ${after.conf}`);
  }
  if (floatDiffers(before.iou, after.iou)) {
    diffs.push(`Effective iou differs: ${formatThreshold(before.iou)} vs ${formatThreshold(after.iou)}`);
  }
  if (before.max_det !== after.max_det) {
    diffs.push(`Effective max_det differs: ${before.max_det} vs ${after.max_det}`);
  }
  if (before.multi_label !== after.multi_label) {
    diffs.push(`Effective multi_label differs: ${before.multi_label} vs ${after.multi_label}`);
  }
  if (before.head !== after.head) {
    diffs.push(`Effective head differs: ${before.head} vs ${after.head}`);
  }
  if (before.fusion !== after.fusion) {
    diffs.push(`Effective fusion differs: ${before.fusion} vs ${after.fusion}`);
  }
  if (floatDiffers(before.fusion_iou, after.fusion_iou)) {
    diffs.push(`Effective fusion_iou differs: ${formatThreshold(before.fusion_iou)} vs ${formatThreshold(after.fusion_iou)}`);
  }
  if (before.score !== after.score) {
    diffs.push(`Effective score differs: ${before.score} vs ${after.score}`);
  }
  if (before.nms_kind !== after.nms_kind) {
    diffs.push(`Effective nms_kind differs: ${before.nms_kind} vs ${after.nms_kind}`);
  }
  const sigmaA = normalizeSigma(before.nms_sigma);
  const sigmaB = normalizeSigma(after.nms_sigma);
  if ((sigmaA === null) !== (sigmaB === null) || (sigmaA !== null && sigmaB !== null && floatDiffers(sigmaA, sigmaB))) {
    diffs.push(`Effective nms_sigma differs: ${sigmaA ?? 'none'} vs ${sigmaB ?? 'none'}`);
  }
  if (floatDiffers(before.iou_alpha, after.iou_alpha)) {
    diffs.push(`Effective iou_alpha differs: ${formatThreshold(before.iou_alpha)} vs ${formatThreshold(after.iou_alpha)}`);
  }
  if (before.refine_edges !== after.refine_edges) {
    diffs.push(`Effective refine_edges differs: ${before.refine_edges} vs ${after.refine_edges}`);
  }
  return diffs;
}

/** Returns true iff `before` and `after` have compatible execution-affecting `EffectiveInference` settings. */
export function effectiveSettingsMatch(
  before?: EffectiveInference | null,
  after?: EffectiveInference | null,
): boolean {
  return describeEffectiveMismatch(before, after).length === 0;
}
