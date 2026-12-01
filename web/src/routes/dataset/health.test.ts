// Unit tests for dataset health checks, insights, histogram labels, and training-split eligibility.
import { describe, expect, it } from 'vitest';
import type { IssueCounts } from '$lib/api/types';
import { computeDatasetInsights, countBinLabel, findingCount, healthChecks, noTraining, shareBelow, sizeBinLabel } from './health';
import { makeDataset, makeStats } from './testHelpers';

const ds = (over = {}) => makeDataset({ id: 'ds_x', name: 'x', path: '/x', classes: ['a', 'b', 'c'], splits: { train: 800, val: 200, test: 0 }, ...over });
const st = (over = {}) => makeStats({ class_counts: [1000, 1000, 1000], box_size_hist: { edges: [0, 0.05, 0.1, 1], counts: [10, 990, 2000] }, boxes_per_image_hist: { edges: [0, 1, 2, 4], counts: [0, 500, 500] }, ...over });
const counts = (error: number, warning: number, by_kind: IssueCounts['by_kind'] = {}): IssueCounts => ({ error, warning, info: 0, by_kind });

describe('healthChecks & findingCount', () => {
  it('reports ok for a clean dataset and counts all non-ok findings with actions', () => {
    expect(healthChecks(ds(), st()).map((x) => x.id)).toEqual(['ok']);
    expect(findingCount(healthChecks(ds(), st()))).toBe(0);

    const h = healthChecks(ds(), st({ broken_labels: 3, empty_images: 20, box_size_hist: { edges: [0, 0.05, 1], counts: [500, 2500] } }));
    expect(h.map((x) => x.severity)).toEqual(['danger', 'warning', 'info']);
    expect(findingCount(h)).toBe(3);
    expect(h.find((x) => x.id === 'tiny')?.action).toEqual({ label: 'Train at 960 px', path: '/runs/new?dataset=ds_x&imgsz=960' });
  });

  it('flags imbalance, ordering, tiny boxes, empty shares, missing val, and singular small-dataset text', () => {
    const one = healthChecks(ds({ splits: { train: 1, val: 0, test: 0 } }), st()).find((x) => x.id === 'small')!;
    expect([one.title, one.short, one.tiny]).toEqual(['Small dataset (1 image)', 'only 1 image', '1 image']);
    expect(healthChecks(ds({ splits: { train: 120, val: 30, test: 0 } }), st()).find((x) => x.id === 'small')?.title).toBe('Small dataset (150 images)');

    const imb = healthChecks(ds(), st({ class_counts: [1200, 600, 200] }));
    expect(imb.find((x) => x.id === 'imbalance')).toMatchObject({ severity: 'warning', title: expect.stringContaining('6.0×'), detail: expect.stringContaining('a has 1,200') });
    expect(imb.some((x) => x.id === 'ok')).toBe(false);

    const ordered = healthChecks(ds(), st({ broken_labels: 3, class_counts: [1000, 0, 1000], empty_images: 5 }));
    expect([ordered[0]?.severity, ordered[1]?.severity, ordered.at(-1)?.id]).toEqual(['danger', 'danger', 'empty']);

    expect(healthChecks(ds(), st({ box_size_hist: { edges: [0, 0.05, 0.1, 1], counts: [400, 600, 2000] } })).find((x) => x.id === 'tiny')?.title).toMatch(/^13% /);
    expect(healthChecks(ds(), st({ box_size_hist: { edges: [0, 0.05, 0.1, 1], counts: [250, 750, 2000] } })).some((x) => x.id === 'tiny')).toBe(false);
    expect(healthChecks(ds(), st({ empty_images: 12 })).find((x) => x.id === 'empty')?.severity).toBe('info');
    expect(healthChecks(ds(), st({ empty_images: 300 })).find((x) => x.id === 'empty')?.severity).toBe('warning');
    expect(healthChecks(ds({ splits: { train: 1000, val: 0, test: 0 } }), st()).some((x) => x.id === 'no-val')).toBe(true);
  });

  it('merges dataset-check issue counts without double-counting label errors', () => {
    const w = healthChecks(ds(), st(), counts(0, 4));
    expect(w.find((x) => x.id === 'check-warnings')).toMatchObject({ title: '4 warnings from the dataset check', short: '4 check warnings', issues: 'warning' });
    expect(findingCount(w)).toBe(1);
    expect(healthChecks(ds(), st(), counts(0, 0)).map((x) => x.id)).toEqual(['ok']);
    expect(healthChecks(ds(), st(), counts(2, 0)).map((x) => x.id)).toEqual(['check-errors']);

    const broken = healthChecks(ds(), st({ broken_labels: 3 }), counts(3, 0));
    expect(broken.map((x) => x.id)).toEqual(['broken']);
    expect(broken[0]).toMatchObject({ issues: 'error', kinds: ['broken_label', 'class_overflow', 'out_of_range_box'] });
    expect(broken[0]?.detail).toContain('this page updates by itself');
    expect(broken[0]?.detail).not.toContain('re-register');

    expect(healthChecks(ds(), st({ broken_labels: 3 }), counts(3, 0, { broken_label: 1, class_overflow: 1, out_of_range_box: 1 })).map((x) => x.id)).toEqual(['broken']);
    const mixed = healthChecks(ds(), st({ broken_labels: 3 }), counts(5, 0, { broken_label: 3, corrupt_image: 1, missing_image: 1 }));
    expect([mixed.map((x) => x.id), mixed.map((x) => x.files)]).toEqual([['broken', 'check-errors'], [3, 2]]);
  });

  it('formats histogram bin labels, shares below a limit, and noTraining explanations', () => {
    const edges = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1];
    expect(edges.slice(0, -1).map((lo, i) => sizeBinLabel(lo, edges[i + 1] ?? 1))).toEqual(['<1%', '1–2%', '2–5%', '5–10%', '10–20%', '20–50%', '≥50%']);
    expect([countBinLabel(0, 1, false), countBinLabel(2, 4, false), countBinLabel(32, 64, true)]).toEqual(['0', '2–3', '32+']);
    expect(shareBelow({ edges: [0, 1, 2, 3], counts: [1, 1, 2] }, 2)).toBe(0.5);

    expect(noTraining(ds())).toBeNull();
    for (const [splits, want] of [
      [{ train: 0, val: 0, test: 72 }, 'all 72 images are in the test split'],
      [{ train: 0, val: 1, test: 0 }, 'its 1 image is in the val split'],
      [{ train: 0, val: 1200, test: 30 }, 'its 1,230 images are in the val and test splits'],
      [{ train: 0, val: 0, test: 0 }, 'it has no images'],
    ] as const) {
      expect(noTraining(ds({ splits }))?.where).toBe(want);
    }
  });
});

describe('computeDatasetInsights', () => {
  it('computes balanced, imbalanced, missing-class, and empty-dataset insights', () => {
    const clean = computeDatasetInsights(makeDataset(), makeStats());
    expect(clean).toMatchObject({
      totalImages: 1000, imbalanceRatio: 1.2, imbalanced: false, balanceTone: 'ok', qualityTone: 'ok',
      underrepresented: [], missingClasses: [], noVal: false, noTrain: false,
    });
    expect(clean.boxesPerImage).toBeCloseTo(3.0);
    expect([clean.mostCommon?.name, clean.rarest?.name]).toEqual(['bolt', 'washer']);
    expect(clean.splits.map((s) => [s.split, Math.round(s.pct)])).toEqual([['train', 80], ['val', 15], ['test', 5]]);

    const imb = computeDatasetInsights(makeDataset(), makeStats({ boxes: 1270, class_counts: [1000, 220, 50] }));
    expect(imb).toMatchObject({ imbalanceRatio: 20, imbalanced: true, balanceTone: 'warning' });
    expect([imb.underrepresented.map((c) => c.name), imb.rarest?.cls]).toEqual([['washer'], 2]);

    const bad = computeDatasetInsights(
      makeDataset({ splits: { train: 100, val: 0, test: 0 } }),
      makeStats({ boxes: 500, empty_images: 15, broken_labels: 2, class_counts: [400, 100, 0], box_size_hist: { edges: [0, 0.05, 1], counts: [120, 380] } }),
      { error: 2, warning: 4, info: 15, by_kind: { clipped_box: 4 } },
    );
    expect(bad).toMatchObject({
      missingClasses: [{ cls: 2, name: 'washer' }], balanceTone: 'danger', qualityTone: 'danger',
      emptyWarn: true, tinyWarn: true, checkWarnings: 4, noVal: true,
    });

    const empty = computeDatasetInsights(
      makeDataset({ splits: { train: 0, val: 0, test: 0 } }),
      makeStats({ boxes: 0, class_counts: [0, 0, 0], box_size_hist: { edges: [0, 1], counts: [0] } }),
    );
    expect(empty).toMatchObject({ totalImages: 0, boxesPerImage: null, imbalanceRatio: null, emptyPct: 0, tinyBoxPct: 0, noTrain: true, noVal: true });
  });
});
