// @vitest-environment happy-dom
// Detail pages whose object is gone say so once through ErrorState, with one way to the list;
// a registered dataset whose folder is gone says its folder is missing and offers to remove it.
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { MockApi } from '$lib/api/mock';
import Dataset from './Dataset';
import Run from './Run';
import { openRoute, q, qa, teardownRoute, until } from './routeTestHarness.testing';

afterEach(teardownRoute);

const buttons = (t: HTMLElement, label: string) => qa('a, button', t).filter((b) => b.textContent?.trim() === label);

describe('not found', () => {
  it('a deleted run says so once, with one way to the runs', async () => {
    const { target } = openRoute('/runs/run_nope', () => <Run />, { api: 'normal' });
    await until(() => target.textContent?.includes('Run not found'), 'not-found state');
    expect(target.textContent).toContain('This run was deleted or the link is wrong.');
    expect(target.textContent).not.toContain('Check the run id');
    expect([qa('.err', target).length, buttons(target, 'All runs').length]).toEqual([1, 1]);
    expect(q('.page > header a[href="#/runs"]', target)?.textContent?.trim()).toBe('All runs');
    expect(q('.err a, .err button', target)).toBeNull();
  });

  it('a dataset whose folder is gone says the folder is missing and offers to remove it, not that it was deleted', async () => {
    const api = new MockApi('normal', 0);
    vi.spyOn(api, 'dataset').mockRejectedValue(
      new ApiError(404, 'path_not_found', "the folder of dataset 'shapes' is gone: 'D:/data/shapes' does not exist", undefined, 'GET /api/datasets/ds_shapes'),
    );
    const { target } = openRoute('/datasets/ds_shapes', () => <Dataset />, { api });
    await until(() => buttons(target, 'Remove from FOLO').length > 0, 'folder-missing state');
    expect(target.textContent).toContain('Folder missing');
    expect(target.textContent).not.toContain('deleted or the link is wrong');
    expect(target.textContent).not.toContain('Dataset not found');
  });
});
