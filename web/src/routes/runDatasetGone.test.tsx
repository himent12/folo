// @vitest-environment happy-dom
// A run whose dataset was removed (datasets F2, stress s3-live-3): keeps recorded name/classes without dead links
// and updates live when the dataset is removed while the page is open.
import { afterEach, describe, expect, it, vi } from 'vitest';
import { MockApi } from '$lib/api/mock';
import Run from './Run';
import { openRoute, q, qa, teardownRoute, tickFake, until } from './routeTestHarness.testing';

afterEach(teardownRoute);

describe('a run whose dataset was removed', () => {
  it('keeps the recorded name and classes, links nowhere, and its samples say the dataset was removed', async () => {
    const api = new MockApi('normal', 0);
    const done = (await api.runs()).find((r) => r.status === 'completed' && r.config.dataset_id === 'ds_shapes')!;
    expect(done.dataset).toEqual({ name: 'shapes', classes: ['circle', 'square', 'triangle'] });
    await api.deleteDataset('ds_shapes');
    const { target } = openRoute(`/runs/${done.id}`, () => <Run />, { api, syncHistory: false });
    await until(() => q('#samples .gone', target) && q('#per-class tbody tr', target), 'loaded');

    expect(q('.run-meta', target)?.textContent).toContain('shapes (removed)');
    expect(q('.run-meta a[href^="#/datasets/"]', target)).toBeNull();
    expect(q('#samples .gone', target)?.textContent).toContain('The dataset was removed');
    expect(qa('#samples button', target).some((b) => b.textContent?.trim() === 'Retry')).toBe(false);
    expect(qa('#per-class tbody tr', target).map((r) => q('td', r)?.textContent?.trim()).sort()).toEqual(['circle', 'square', 'triangle']);
    expect(q('#samples', target)?.textContent).toContain('Validation samples');
    expect(q('#chart-map-title', target)?.firstChild?.textContent?.trim()).toBe('Validation mAP');
    expect(target.textContent).not.toContain('Evaluation');
  });

  it('says so when the dataset is removed while the page is open', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const api = new MockApi('normal', 0);
    const done = (await api.runs()).find((r) => r.status === 'completed' && r.config.dataset_id === 'ds_shapes')!;
    const { target } = openRoute(`/runs/${done.id}`, () => <Run />, { api, syncHistory: false });
    await until(() => q('.run-meta a[href^="#/datasets/"]', target), 'dataset link');
    expect(q('.run-meta', target)?.textContent).not.toContain('(removed)');
    await api.deleteDataset('ds_shapes');
    await tickFake(5000);
    await until(() => q('.run-meta', target)?.textContent?.includes('shapes (removed)'), 'removed');
    expect(q('.run-meta a[href^="#/datasets/"]', target)).toBeNull();
  });
});
