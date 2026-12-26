// @vitest-environment happy-dom
// Unit + DOM tests verifying held-out before/after `/api/val` effective inference compatibility checks.
import { describe, expect, it } from 'vitest';
import { MockApi } from '$lib/api/mock';
import type { Dataset, EffectiveInference, Model, ValRequest } from '$lib/api/types';
import { evaluateBeforeAfterModels, type EvaluateBeforeAfterResult } from '$lib/video/handoff';
import { createTestScope } from '../../../framework/testing';
import { EvalComparisonReport } from './BeforeAfterPanel';
import { describeEffectiveMismatch, effectiveSettingsMatch } from './helpers';
import { makeEffective, makeValReport } from './testHelpers';

const scope = createTestScope({ autoAfterEach: true, autoFlush: true });
const mountReport = (result: EvaluateBeforeAfterResult) => scope.mount(() => <EvalComparisonReport result={result} />).target;

function evaluateHoldout(opts: { beforeEffective?: EffectiveInference; afterEffective?: EffectiveInference; seenRequests?: ValRequest[] }) {
  const dataset: Dataset = {
    id: 'ds_holdout', name: 'court-holdout', path: 'D:/data/court-holdout', format: 'yolo',
    classes: ['person', 'ball'], created: '2026-11-08T00:00:00Z', splits: { train: 40, val: 10, test: 12 },
  };
  const beforeModel: Model = {
    id: 'folo-n', name: 'folo-n', arch: 'folo-n', imgsz: 640, classes: ['person', 'ball'],
    params: 2_366_352, flops_g: 5.49, bytes: 1_800_000, created: '2026-11-01T00:00:00Z',
    run_id: null, metrics: null, head: 'o2m', source: 'published',
  };
  const afterModel: Model = { ...beforeModel, id: 'm_tuned', name: 'court-tuned-best', run_id: 'run_1', source: 'run' };
  const scores = {
    before: [
      { class: 0, map50: 0.66, map50_95: 0.44, precision: 0.72, recall: 0.64, truths: 18 },
      { class: 1, map50: 0.58, map50_95: 0.38, precision: 0.68, recall: 0.56, truths: 10 },
    ],
    after: [
      { class: 0, map50: 0.78, map50_95: 0.55, precision: 0.83, recall: 0.75, truths: 18 },
      { class: 1, map50: 0.70, map50_95: 0.49, precision: 0.79, recall: 0.67, truths: 10 },
    ],
  };
  return evaluateBeforeAfterModels({
    dataset: async () => dataset,
    model: async (id) => (id === beforeModel.id ? beforeModel : afterModel),
    valModel: async (body) => {
      opts.seenRequests?.push({ ...body });
      const isBefore = body.model_id === beforeModel.id;
      return makeValReport(body, isBefore ? scores.before : scores.after, 12, {
        datasetName: dataset.name, revision: 'sha256:holdout-v1',
        effective: isBefore ? opts.beforeEffective : opts.afterEffective,
      });
    },
  }, { datasetId: dataset.id, beforeModelId: beforeModel.id, afterModelId: afterModel.id, split: 'test', imgsz: 640, conf: 0.001, iou: 0.7 });
}

describe('video held-out effective inference compatibility', () => {
  it('ignores metadata-only differences and detects every execution-affecting field mismatch', () => {
    const base = makeEffective({ checkpoint_profile: 'coco_o2m', preset: undefined, overrides: ['iou'], notes: ['raw legacy mode'] });
    const tuned = makeEffective({ checkpoint_profile: 'custom_o2m', preset: null, overrides: [], notes: [], nms_sigma: undefined });
    expect([
      effectiveSettingsMatch(base, tuned), describeEffectiveMismatch(base, tuned),
      effectiveSettingsMatch(undefined, undefined), effectiveSettingsMatch(null, null),
      effectiveSettingsMatch(base, undefined), describeEffectiveMismatch(base, undefined)[0],
      effectiveSettingsMatch(undefined, tuned), describeEffectiveMismatch(undefined, tuned)[0],
    ]).toEqual([
      true, [], true, true, false, expect.stringContaining('before present, after missing'),
      false, expect.stringContaining('before missing, after present'),
    ]);

    const mutations = {
      imgsz: 512, rect: true, conf: 0.25, iou: 0.78, max_det: 100, multi_label: false, head: 'o2o',
      fusion: 'sebf', fusion_iou: 0.65, score: 'dfl-rank', nms_kind: 'diou', nms_sigma: 0.5, iou_alpha: 0.25, refine_edges: true,
    } satisfies Partial<EffectiveInference>;
    for (const [field, value] of Object.entries(mutations)) {
      const changed = makeEffective({ [field]: value }), diffs = describeEffectiveMismatch(base, changed);
      expect([effectiveSettingsMatch(base, changed), diffs.length, diffs[0]], field).toEqual([false, 1, expect.stringContaining(field)]);
    }
  });

  it('keeps published COCO baseline vs custom tuned model matched in legacy raw mode and shows deltas', async () => {
    const seen: ValRequest[] = [];
    const result = await evaluateHoldout({ seenRequests: seen, beforeEffective: makeEffective({ checkpoint_profile: 'coco_o2m' }), afterEffective: makeEffective() });
    expect(seen).toHaveLength(2);
    for (const req of seen) expect([req.iou, req.preset]).toEqual([0.7, undefined]);
    const root = mountReport(result);
    expect([
      result.comparison.settingsMatched, result.comparison.verdict,
      root.querySelector('[data-eval-report]')?.getAttribute('data-verdict'), root.querySelector('[data-eval-unmatched]'),
      root.textContent?.includes('+11.0 pp'), root.textContent?.includes('Δ mAP50-95'), root.textContent?.includes('Improved'),
    ]).toEqual([true, 'improved', 'improved', null, true, true, true]);
  });

  it('keeps MockApi published COCO baseline vs custom model matched on /api/val with explicit iou', async () => {
    const result = await evaluateBeforeAfterModels(new MockApi('normal', 0), {
      datasetId: 'ds_fasteners', beforeModelId: 'folo-n', afterModelId: 'm_coco_s', split: 'val', imgsz: 640, conf: 0.001, iou: 0.7,
    });
    const b = result.beforeReport.effective, a = result.afterReport.effective;
    expect([b?.checkpoint_profile, a?.checkpoint_profile, b?.preset, a?.preset, b?.fusion, b?.score, b?.iou, result.comparison.settingsMatched])
      .toEqual(['coco_o2m', 'custom_o2m', undefined, undefined, 'none', 'none', 0.7, true]);
  });

  it('suppresses deltas and names differing fields when returned effective settings mismatch', async () => {
    const result = await evaluateHoldout({
      beforeEffective: makeEffective({ preset: 'accurate', checkpoint_profile: 'coco_o2m', fusion: 'sebf', score: 'dfl-rank', iou: 0.78, refine_edges: true }),
      afterEffective: makeEffective({ preset: undefined }),
    });
    const root = mountReport(result), banner = root.querySelector('[data-eval-unmatched]')?.textContent ?? '', txt = root.textContent ?? '';
    expect([result.comparison.settingsMatched, result.comparison.verdict, root.querySelector('[data-eval-report]')?.getAttribute('data-verdict')])
      .toEqual([false, 'unmatched', 'unmatched']);
    for (const needle of ['Effective iou differs: 0.78 vs 0.70', 'Effective fusion differs: sebf vs none', 'Effective score differs: dfl-rank vs none', 'Effective refine_edges differs: true vs false']) {
      expect(banner).toContain(needle);
    }
    expect(txt).toContain('Settings unmatched — deltas suppressed');
    for (const banned of ['Δ mAP50-95', 'Δ Prec', 'Δ Recall', '+11.0 pp', 'Improved', 'Regressed']) expect(txt).not.toContain(banned);
  });

  it('withholds deltas when only one evaluation reports effective settings and preserves legacy behavior when both omit it', async () => {
    const mixed = await evaluateHoldout({ beforeEffective: makeEffective({ checkpoint_profile: 'coco_o2m' }) });
    const mixedRoot = mountReport(mixed);
    expect([mixed.comparison.settingsMatched, mixed.comparison.verdict, mixedRoot.querySelector('[data-eval-unmatched]')?.textContent?.includes('before present, after missing'), mixedRoot.textContent?.includes('Δ mAP50-95')])
      .toEqual([false, 'unmatched', true, false]);

    const legacy = await evaluateHoldout({});
    const legacyRoot = mountReport(legacy);
    expect([legacy.comparison.settingsMatched, legacy.comparison.verdict, legacyRoot.querySelector('[data-eval-unmatched]'), legacyRoot.textContent?.includes('Δ mAP50-95'), legacyRoot.textContent?.includes('+11.0 pp')])
      .toEqual([true, 'improved', null, true, true]);
  });
});
