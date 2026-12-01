// @vitest-environment happy-dom
import { signal } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import type { Split } from '$lib/api/types';
import DatasetInsights from './DatasetInsights';
import { click, makeDataset, makeStats, q, qa, useDatasetDom } from './testHelpers';

const DS = makeDataset({ id: 'ds_fasteners', name: 'fasteners', path: '/data/fasteners', classes: ['bolt', 'nut', 'washer', 'rivet'], splits: { train: 800, val: 160, test: 40 } });
const CLEAN_ST = makeStats({ boxes: 1600, class_counts: [420, 410, 390, 380], box_size_hist: { edges: [0, 0.05, 1], counts: [20, 1580] }, boxes_per_image_hist: { edges: [0, 1, 2, 4], counts: [0, 400, 600] } });

describe('DatasetInsights', () => {
  const env = useDatasetDom();
  const root = () => q('[data-dataset-insights]', env.target);

  it('renders class imbalance, quality indicators, split breakdown, and quick-jump controls', () => {
    const activeClass = signal<number | undefined>(undefined);
    const activeSplit = signal<'all' | Split>('all');
    const onSelectClass = vi.fn((c: number | undefined) => activeClass.set(c));
    const onSelectSplit = vi.fn((s: 'all' | Split) => activeSplit.set(s));
    const onOpenStats = vi.fn();

    env.mount(() => (
      <DatasetInsights
        dataset={DS}
        stats={makeStats({ boxes: 1450, empty_images: 140, broken_labels: 2, class_counts: [900, 400, 110, 40], box_size_hist: { edges: [0, 0.05, 1], counts: [220, 1230] }, boxes_per_image_hist: { edges: [0, 1, 2, 4], counts: [140, 400, 460] } })}
        counts={{ error: 2, warning: 5, info: 140, by_kind: {} }}
        activeClass={activeClass.get()}
        activeSplit={activeSplit.get()}
        onSelectClass={onSelectClass}
        onSelectSplit={onSelectSplit}
        onOpenStats={onOpenStats}
      />
    ));

    for (const s of ['22.5× class imbalance', 'bolt', 'rivet', '2 broken', '140 empty (14%)', '15% tiny', '5 warnings']) {
      expect(root().textContent).toContain(s);
    }

    const jumpBtn = q<HTMLButtonElement>('[data-inspect-rarest]', env.target);
    expect(jumpBtn.textContent).toContain('Inspect rarest: rivet');
    click(jumpBtn);
    expect([onSelectClass.mock.calls.at(-1)?.[0], jumpBtn.getAttribute('aria-pressed')]).toEqual([3, 'true']);
    click(jumpBtn);
    expect(onSelectClass).toHaveBeenLastCalledWith(undefined);

    const valPill = qa<HTMLButtonElement>('.spill', env.target).find((b) => b.textContent?.includes('val'))!;
    click(valPill);
    expect(onSelectSplit).toHaveBeenLastCalledWith('val');
    click(valPill);
    expect(onSelectSplit).toHaveBeenLastCalledWith('all');

    click(q<HTMLButtonElement>('.stats-link', env.target));
    expect(onOpenStats).toHaveBeenCalledTimes(1);
  });

  it('renders clean summary, unreadable errors, sub-1% empty share, duplicate audit counts, and hides 0-image split bar', () => {
    const baseProps = { activeClass: undefined, activeSplit: 'all' as const, onSelectClass: () => {}, onSelectSplit: () => {}, onOpenStats: () => {} };

    env.open(DatasetInsights, { dataset: DS, stats: CLEAN_ST, ...baseProps });
    expect([root().textContent?.includes('1.1× balanced'), root().textContent?.includes('Labels clean'), q('[data-empty-indicator]', env.target)]).toEqual([true, true, null]);

    env.open(DatasetInsights, {
      dataset: { ...DS, splits: { train: 5000, val: 0, test: 0 } },
      stats: makeStats({ boxes: 10000, empty_images: 1, broken_labels: 3, class_counts: [2500, 2500, 2500, 2500], box_size_hist: { edges: [0, 0.05, 1], counts: [0, 10000] }, boxes_per_image_hist: { edges: [0, 1, 2, 4], counts: [1, 0, 4999] } }),
      counts: { error: 5, warning: 0, info: 1, by_kind: { broken_label: 3, corrupt_image: 1, missing_image: 1 } },
      ...baseProps,
    });
    for (const s of ['3 broken', '2 unreadable', '1 empty (<1%)', 'no val']) expect(root().textContent).toContain(s);

    env.open(DatasetInsights, {
      dataset: { ...DS, splits: { train: 0, val: 0, test: 0 } },
      stats: makeStats({ boxes: 0, class_counts: [0, 0, 0, 0], box_size_hist: { edges: [0, 1], counts: [0] }, boxes_per_image_hist: { edges: [0, 1], counts: [0] } }),
      ...baseProps,
    });
    expect(q('.split-bar', env.target)).toBeNull();

    env.open(DatasetInsights, {
      dataset: DS,
      stats: CLEAN_ST,
      counts: { error: 0, warning: 6, info: 0, by_kind: { duplicate_image: 3, duplicate_label: 1, clipped_box: 2 } },
      ...baseProps,
    });
    expect(q('[data-duplicate-images]', root()).textContent).toContain('3 duplicate images');
    expect(q('[data-duplicate-labels]', root()).textContent).toContain('1 duplicate label');
    expect(root().textContent).toContain('2 other warnings');
    expect(root().textContent).not.toContain('Labels clean');
  });
});
