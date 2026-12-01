// @vitest-environment happy-dom
import { flush, signal } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { click, makeStats, q, until, useDatasetDom } from '../dataset/testHelpers';
import DatasetCard from './DatasetCard';
import type { ListedDataset } from './problem';

describe('DatasetCard', () => {
  const env = useDatasetDom();

  async function mountCard(initial: (first: ListedDataset) => ListedDataset) {
    vi.stubGlobal('IntersectionObserver', undefined);
    const [first] = await env.api.datasets();
    const asked = vi.spyOn(env.api, 'datasetImages');
    const ds = signal<ListedDataset>(initial(first!));
    env.mount(() => <DatasetCard dataset={ds.get()} />);
    return { first: first!, ds, asked };
  }

  it('reads its mosaic again when the refresh finds the folder back or the dataset changes', async () => {
    const { first, ds, asked } = await mountCard((f) => ({ ...f, problem: 'missing' }));
    expect(asked).not.toHaveBeenCalled();
    expect(q('.mosaic .none', env.target)).not.toBeNull();

    ds.set({ ...first });
    flush();
    expect(asked).toHaveBeenCalledTimes(1);
    await until(() => q('.mosaic .dsimg', env.target), 'mosaic');
    expect(q('.mosaic .none', env.target)).toBeNull();

    ds.set({ ...first });
    flush();
    expect(asked).toHaveBeenCalledTimes(1);
    ds.set({ ...first, splits: { ...first.splits, train: first.splits.train + 8 } });
    flush();
    expect(asked).toHaveBeenCalledTimes(2);
  });

  it('offers Retry when its read fails, and tries again by itself on the next refresh', async () => {
    const real = env.api.datasetImages.bind(env.api);
    let down = true;
    vi.spyOn(env.api, 'datasetImages').mockImplementation((...a) => (down ? Promise.reject(new Error('offline')) : real(...a)));
    const { first, ds, asked } = await mountCard((f) => ({ ...f }));
    const retry = await until(() => q<HTMLButtonElement>('.mosaic .none button', env.target), 'Retry button');
    expect(retry.getAttribute('aria-label')).toBe(`Retry the images of ${first.name}`);
    expect(asked).toHaveBeenCalledTimes(1);

    click(retry);
    expect(asked).toHaveBeenCalledTimes(2);
    await until(() => q('.mosaic .none button', env.target), 'still failed');

    down = false;
    ds.set({ ...first });
    flush();
    expect(asked).toHaveBeenCalledTimes(3);
    await until(() => q('.mosaic .dsimg', env.target), 'recovered mosaic');
    expect(q('.mosaic .none', env.target)).toBeNull();
  });

  it('skips refetch when initial progressive stats arrive, but reloads when box count changes later', async () => {
    const [first] = await env.api.datasets();
    const detail = await env.api.dataset(first!.id);
    const { ds, asked } = await mountCard((f) => ({ ...f, stats: undefined, pending: true }));
    expect(asked).toHaveBeenCalledTimes(1);
    expect(q('.foot [aria-hidden="true"]', env.target)).not.toBeNull();

    ds.set({ ...detail });
    flush();
    expect(asked).toHaveBeenCalledTimes(1);

    ds.set({ ...detail, stats: { ...detail.stats!, boxes: detail.stats!.boxes + 3 } });
    flush();
    expect(asked).toHaveBeenCalledTimes(2);
  });

  it('refreshes mosaic and busts thumbnail URLs when dataset revision or class counts change', async () => {
    vi.spyOn(env.api, 'imageUrl').mockImplementation(async (dsId, imgId, thumb) => `/api/datasets/${dsId}/images/${imgId}${thumb ? `?thumb=${thumb}` : ''}`);
    const { first, ds, asked } = await mountCard((f) => ({ ...f, revision: 'rev-a' }));

    await until(() => q<HTMLImageElement>('.mosaic .dsimg img', env.target)?.getAttribute('src'), 'initial mosaic');
    expect(asked).toHaveBeenCalledTimes(1);
    expect(q<HTMLImageElement>('.mosaic .dsimg img', env.target).getAttribute('src')).not.toContain('rev=');

    ds.set({ ...first, revision: 'rev-b' });
    flush();
    expect(asked).toHaveBeenCalledTimes(2);
    await until(() => q<HTMLImageElement>('.mosaic .dsimg img', env.target)?.getAttribute('src')?.includes('rev=1'), 'rev=1 thumbnail');

    const withStats: ListedDataset = { ...first, revision: undefined, stats: makeStats({ boxes: 10, class_counts: [5, 5], box_size_hist: { edges: [0, 1], counts: [10] }, boxes_per_image_hist: { edges: [0, 5], counts: [4] } }) };
    ds.set(withStats);
    flush();
    const beforeSwap = asked.mock.calls.length;
    ds.set({ ...withStats, stats: { ...withStats.stats!, class_counts: [4, 6] } });
    flush();
    expect(asked).toHaveBeenCalledTimes(beforeSwap + 1);
  });
});
