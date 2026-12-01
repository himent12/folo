import { describe, expect, it } from 'vitest';
import type { ModelEval } from '$lib/api/types';
import { evalSource, fallbackNotice, imagesOf, matrixAt, matrixVsPr, runEvalSource, scoresTitle, type EvalSource } from './evaluated';

const base: ModelEval = { pr: [], confusion: [], per_class: [], images: 360 };
const val: EvalSource = { datasetId: 'ds_fasteners', datasetName: 'fasteners', split: 'val', fallback: null };
const fellBack: EvalSource = {
  datasetId: 'ds_fasteners_mini',
  datasetName: 'fasteners-mini',
  split: 'train',
  fallback: { requested: 'val', reason: 'empty_split', message: "dataset 'fasteners-mini' has no val images, so this is its train split (24 images): training-set numbers, not held-out ones" },
};
const unknown: EvalSource = { datasetId: null, datasetName: null, split: null, fallback: null };

describe('evaluated', () => {
  it('reads provenance, treats missing fields as unknown, and maps fallback without split to train', () => {
    expect(evalSource(base)).toEqual(unknown);
    expect(evalSource({ ...base, dataset_id: 'ds_fasteners', dataset_name: 'fasteners', split: 'val', split_fallback: null })).toEqual(val);
    expect(evalSource({ ...base, split_fallback: fellBack.fallback }).split).toBe('train');
  });

  it('builds fallbackNotice only off validation and preserves dataset casing', () => {
    const off: EvalSource[] = [
      fellBack,
      { ...fellBack, datasetName: null },
      { ...fellBack, fallback: { requested: 'val', reason: 'unreadable', message: 'val labels could not be read' } },
      { ...val, split: 'train' },
    ];
    for (const s of off) expect(fallbackNotice(s)?.text, JSON.stringify(s)).toMatch(/^Evaluated on the training split: /);
    expect(fallbackNotice(fellBack)!.why).toMatch(/^fasteners-mini has no validation images/);
    expect(fallbackNotice({ ...fellBack, datasetName: null })!.why).toMatch(/^This dataset has no validation images/);
    expect([fallbackNotice(val), fallbackNotice(unknown)]).toEqual([null, null]);
  });

  it('formats imagesOf, confusion-matrix thresholds, and runEvalSource / scoresTitle', () => {
    expect([
      imagesOf(val, 360), imagesOf(fellBack, 24), imagesOf(unknown, 1500), imagesOf({ ...val, split: null }, 1),
    ]).toEqual(['360 validation images of fasteners', '24 training images of fasteners-mini', '1,500 images', '1 image of fasteners']);

    const m = matrixAt({ ...base, confusion_conf: 0.25, confusion_iou: 0.45 });
    expect([m, matrixAt(base), matrixAt({ ...base, confusion_conf: 0.25, confusion_iou: null })]).toEqual([{ conf: 0.25, iou: 0.45 }, null, null]);
    expect(matrixVsPr(m, 'at conf 0.31 (best F1)')).toContain('confidence is above 0.25');
    expect(matrixVsPr(null, 'at conf 0.31 (best F1)')).not.toMatch(/0\.25|0\.45/);

    const mini = runEvalSource({ id: 'ds_m', name: 'fasteners-mini', splits: { train: 24, val: 0, test: 0 } });
    const full = runEvalSource({ id: 'ds_f', name: 'fasteners', splits: { train: 1920, val: 360, test: 120 } });
    expect(mini).toMatchObject({ split: 'train', fallback: { requested: 'val', reason: 'empty_split' } });
    expect([
      scoresTitle(mini), scoresTitle(full), fallbackNotice(full!),
      scoresTitle(runEvalSource(undefined)), scoresTitle(null), scoresTitle(unknown),
      scoresTitle({ datasetId: 'ds_t', datasetName: 'test-only', split: 'test', fallback: null }),
    ]).toEqual(['Training-split', 'Validation', null, 'Evaluation', 'Evaluation', 'Evaluation', 'Test-split']);
  });
});
