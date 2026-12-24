// @vitest-environment happy-dom
// Unit + DOM tests verifying held-out before/after `/api/val` effective inference compatibility checks.
import { flush } from 'fw';
import { afterEach, describe, expect, it } from 'vitest';
import { MockApi } from '$lib/api/mock';
import type { Dataset, EffectiveInference, Model, ValReport, ValRequest } from '$lib/api/types';
import { evaluateBeforeAfterModels, type EvaluateBeforeAfterResult } from '$lib/video/handoff';
import { render } from '../../../framework/testing';
import { EvalComparisonReport } from './BeforeAfterPanel';
import { describeEffectiveMismatch, effectiveSettingsMatch } from './helpers';

let cleanups: (() => void)[] = [];
afterEach(() => {
  for (const fn of cleanups.splice(0)) fn();
  document.body.innerHTML = '';
});

function mountReport(result: EvaluateBeforeAfterResult) {
  const target = document.createElement('div');
  document.body.appendChild(target);
  const mounted = render(() => <EvalComparisonReport result={result} />, target);
  cleanups.push(() => mounted.unmount());
  flush();
  return target;
}

function makeEffective(overrides: Partial<EffectiveInference> = {}): EffectiveInference {
  return {
    task: 'val',
    imgsz: 640,
    rect: false,
    conf: 0.001,
    iou: 0.7,
    max_det: 300,
    multi_label: true,
    head: 'o2m',
    fusion: 'none',
    fusion_iou: 0.75,
    score: 'none',
    nms_kind: 'standard',
    nms_sigma: null,
    iou_alpha: 0.5,
    refine_edges: false,
    checkpoint_profile: 'custom_o2m',
    ...overrides,
  };
}

function makeFakeEvalApi(opts: {
  beforeEffective?: EffectiveInference;
  afterEffective?: EffectiveInference;
  seenRequests?: ValRequest[];
}) {
  const dataset: Dataset = {
    id: 'ds_holdout',
    name: 'court-holdout',
    path: 'D:/data/court-holdout',
    format: 'yolo',
    classes: ['person', 'ball'],
    created: '2026-11-08T00:00:00Z',
    splits: { train: 40, val: 10, test: 12 },
  };
  const beforeModel: Model = {
    id: 'folo-n',
    name: 'folo-n',
    arch: 'folo-n',
    imgsz: 640,
    classes: ['person', 'ball'],
    params: 2_366_352,
    flops_g: 5.49,
    bytes: 1_800_000,
    created: '2026-11-01T00:00:00Z',
    run_id: null,
    metrics: null,
    head: 'o2m',
    source: 'published',
  };
  const afterModel: Model = {
    ...beforeModel,
    id: 'm_tuned',
    name: 'court-tuned-best',
    run_id: 'run_1',
    source: 'run',
  };

  return {
    dataset: async () => dataset,
    model: async (id: string) => (id === beforeModel.id ? beforeModel : afterModel),
    valModel: async (body: ValRequest): Promise<ValReport> => {
      opts.seenRequests?.push({ ...body });
      const isBefore = body.model_id === beforeModel.id;
      const eff = isBefore ? opts.beforeEffective : opts.afterEffective;
      return {
        model_id: body.model_id,
        dataset_id: dataset.id,
        dataset_name: dataset.name,
        dataset_revision: 'sha256:holdout-v1',
        split: body.split ?? 'test',
        imgsz: body.imgsz ?? 640,
        images: 12,
        val: isBefore
          ? {
              map50: 0.62,
              map50_95: 0.41,
              precision: 0.70,
              recall: 0.60,
              per_class: [
                { class: 0, map50: 0.66, map50_95: 0.44, precision: 0.72, recall: 0.64 },
                { class: 1, map50: 0.58, map50_95: 0.38, precision: 0.68, recall: 0.56 },
              ],
            }
          : {
              map50: 0.74,
              map50_95: 0.52,
              precision: 0.81,
              recall: 0.71,
              per_class: [
                { class: 0, map50: 0.78, map50_95: 0.55, precision: 0.83, recall: 0.75 },
                { class: 1, map50: 0.70, map50_95: 0.49, precision: 0.79, recall: 0.67 },
              ],
            },
        timing: { total_s: 0.14, per_image_ms: 11.7 },
        thresholds: {
          global: { best_conf: 0.35, best_f1: 0.7, precision: 0.7, recall: 0.7 },
          macro_f1: 0.7,
          per_class: [
            { class: 0, best_conf: 0.35, best_f1: 0.7, precision: 0.7, recall: 0.7, truths: 18, preds: 20 },
            { class: 1, best_conf: 0.35, best_f1: 0.7, precision: 0.7, recall: 0.7, truths: 10, preds: 12 },
          ],
        },
        ...(eff !== undefined ? { effective: eff } : {}),
      };
    },
  };
}

describe('video held-out effective inference compatibility', () => {
  it('ignores metadata-only differences and detects every execution-affecting field mismatch', () => {
    const base = makeEffective({
      checkpoint_profile: 'coco_o2m',
      preset: undefined,
      overrides: ['iou'],
      notes: ['raw legacy mode'],
    });
    const tuned = makeEffective({
      checkpoint_profile: 'custom_o2m',
      preset: null,
      overrides: [],
      notes: [],
      nms_sigma: undefined,
    });
    expect(effectiveSettingsMatch(base, tuned)).toBe(true);
    expect(describeEffectiveMismatch(base, tuned)).toEqual([]);

    // Older servers omitting `effective` on both runs remain compatible.
    expect(effectiveSettingsMatch(undefined, undefined)).toBe(true);
    expect(effectiveSettingsMatch(null, null)).toBe(true);

    // Only one side carrying `effective` cannot be verified and must be treated as mismatched.
    expect(effectiveSettingsMatch(base, undefined)).toBe(false);
    expect(describeEffectiveMismatch(base, undefined)[0]).toContain('before present, after missing');
    expect(effectiveSettingsMatch(undefined, tuned)).toBe(false);
    expect(describeEffectiveMismatch(undefined, tuned)[0]).toContain('before missing, after present');

    // Every single execution-affecting field triggers a named mismatch.
    const mutations: [keyof EffectiveInference, Partial<EffectiveInference>][] = [
      ['imgsz', { imgsz: 512 }],
      ['rect', { rect: true }],
      ['conf', { conf: 0.25 }],
      ['iou', { iou: 0.78 }],
      ['max_det', { max_det: 100 }],
      ['multi_label', { multi_label: false }],
      ['head', { head: 'o2o' }],
      ['fusion', { fusion: 'sebf' }],
      ['fusion_iou', { fusion_iou: 0.65 }],
      ['score', { score: 'dfl-rank' }],
      ['nms_kind', { nms_kind: 'diou' }],
      ['nms_sigma', { nms_sigma: 0.5 }],
      ['iou_alpha', { iou_alpha: 0.25 }],
      ['refine_edges', { refine_edges: true }],
    ];
    for (const [field, patch] of mutations) {
      const diffs = describeEffectiveMismatch(base, makeEffective(patch));
      expect(effectiveSettingsMatch(base, makeEffective(patch))).toBe(false);
      expect(diffs.length, `expected 1 mismatch for ${field}`).toBe(1);
      expect(diffs[0]).toContain(field);
    }
  });

  it('keeps published COCO baseline vs custom tuned model matched in legacy raw mode and shows deltas', async () => {
    const seen: ValRequest[] = [];
    const api = makeFakeEvalApi({
      seenRequests: seen,
      beforeEffective: makeEffective({ checkpoint_profile: 'coco_o2m', fusion: 'none', score: 'none', iou: 0.7, refine_edges: false }),
      afterEffective: makeEffective({ checkpoint_profile: 'custom_o2m', fusion: 'none', score: 'none', iou: 0.7, refine_edges: false }),
    });

    const result = await evaluateBeforeAfterModels(api, {
      datasetId: 'ds_holdout',
      beforeModelId: 'folo-n',
      afterModelId: 'm_tuned',
      split: 'test',
      imgsz: 640,
      conf: 0.001,
      iou: 0.7,
    });

    // Explicit `iou: 0.7` without `preset` preserves raw legacy semantics on preset-aware servers.
    expect(seen).toHaveLength(2);
    for (const req of seen) {
      expect(req.iou).toBe(0.7);
      expect(req.preset).toBeUndefined();
    }
    expect(result.comparison.settingsMatched).toBe(true);
    expect(result.comparison.verdict).toBe('improved');

    const root = mountReport(result);
    expect(root.querySelector('[data-eval-report]')?.getAttribute('data-verdict')).toBe('improved');
    expect(root.querySelector('[data-eval-unmatched]')).toBeNull();
    expect(root.textContent).toContain('+11.0 pp');
    expect(root.textContent).toContain('Δ mAP50-95');
    expect(root.textContent).toContain('Improved');
  });

  it('keeps MockApi published COCO baseline vs custom model matched on /api/val with explicit iou', async () => {
    const api = new MockApi('normal', 0);
    const result = await evaluateBeforeAfterModels(api, {
      datasetId: 'ds_fasteners',
      beforeModelId: 'folo-n',
      afterModelId: 'm_coco_s',
      split: 'val',
      imgsz: 640,
      conf: 0.001,
      iou: 0.7,
    });
    expect(result.beforeReport.effective?.checkpoint_profile).toBe('coco_o2m');
    expect(result.afterReport.effective?.checkpoint_profile).toBe('custom_o2m');
    expect(result.beforeReport.effective?.preset).toBeUndefined();
    expect(result.afterReport.effective?.preset).toBeUndefined();
    expect(result.beforeReport.effective?.fusion).toBe('none');
    expect(result.beforeReport.effective?.score).toBe('none');
    expect(result.beforeReport.effective?.iou).toBe(0.7);
    expect(result.comparison.settingsMatched).toBe(true);
  });

  it('suppresses deltas and names differing fields when returned effective settings mismatch', async () => {
    const api = makeFakeEvalApi({
      beforeEffective: makeEffective({
        preset: 'accurate',
        checkpoint_profile: 'coco_o2m',
        fusion: 'sebf',
        score: 'dfl-rank',
        iou: 0.78,
        refine_edges: true,
      }),
      afterEffective: makeEffective({
        preset: undefined,
        checkpoint_profile: 'custom_o2m',
        fusion: 'none',
        score: 'none',
        iou: 0.7,
        refine_edges: false,
      }),
    });

    const result = await evaluateBeforeAfterModels(api, {
      datasetId: 'ds_holdout',
      beforeModelId: 'folo-n',
      afterModelId: 'm_tuned',
      split: 'test',
      imgsz: 640,
      conf: 0.001,
      iou: 0.7,
    });

    expect(result.comparison.settingsMatched).toBe(false);
    expect(result.comparison.verdict).toBe('unmatched');

    const root = mountReport(result);
    expect(root.querySelector('[data-eval-report]')?.getAttribute('data-verdict')).toBe('unmatched');
    const banner = root.querySelector('[data-eval-unmatched]');
    expect(banner).not.toBeNull();
    expect(banner?.textContent).toContain('Effective iou differs: 0.78 vs 0.70');
    expect(banner?.textContent).toContain('Effective fusion differs: sebf vs none');
    expect(banner?.textContent).toContain('Effective score differs: dfl-rank vs none');
    expect(banner?.textContent).toContain('Effective refine_edges differs: true vs false');

    // Misleading directional deltas and class verdicts must be withheld.
    expect(root.textContent).toContain('Settings unmatched — deltas suppressed');
    expect(root.textContent).not.toContain('Δ mAP50-95');
    expect(root.textContent).not.toContain('Δ Prec');
    expect(root.textContent).not.toContain('Δ Recall');
    expect(root.textContent).not.toContain('+11.0 pp');
    expect(root.textContent).not.toContain('Improved');
    expect(root.textContent).not.toContain('Regressed');
  });

  it('withholds deltas when only one evaluation reports effective settings and preserves legacy behavior when both omit it', async () => {
    const mixedApi = makeFakeEvalApi({
      beforeEffective: makeEffective({ checkpoint_profile: 'coco_o2m' }),
      afterEffective: undefined,
    });
    const mixed = await evaluateBeforeAfterModels(mixedApi, {
      datasetId: 'ds_holdout',
      beforeModelId: 'folo-n',
      afterModelId: 'm_tuned',
      split: 'test',
      imgsz: 640,
      conf: 0.001,
      iou: 0.7,
    });
    expect(mixed.comparison.settingsMatched).toBe(false);
    expect(mixed.comparison.verdict).toBe('unmatched');
    const mixedRoot = mountReport(mixed);
    expect(mixedRoot.querySelector('[data-eval-unmatched]')?.textContent).toContain('before present, after missing');
    expect(mixedRoot.textContent).not.toContain('Δ mAP50-95');

    const legacyApi = makeFakeEvalApi({
      beforeEffective: undefined,
      afterEffective: undefined,
    });
    const legacy = await evaluateBeforeAfterModels(legacyApi, {
      datasetId: 'ds_holdout',
      beforeModelId: 'folo-n',
      afterModelId: 'm_tuned',
      split: 'test',
      imgsz: 640,
      conf: 0.001,
      iou: 0.7,
    });
    expect(legacy.comparison.settingsMatched).toBe(true);
    expect(legacy.comparison.verdict).toBe('improved');
    const legacyRoot = mountReport(legacy);
    expect(legacyRoot.querySelector('[data-eval-unmatched]')).toBeNull();
    expect(legacyRoot.textContent).toContain('Δ mAP50-95');
    expect(legacyRoot.textContent).toContain('+11.0 pp');
  });
});
