// @vitest-environment happy-dom
// Deleting a run from its own page (v-shell N10): replaces history entry with /runs so Back never hits "Run not found".
import { afterEach, describe, expect, it, vi } from 'vitest';
import { MockApi } from '$lib/api/mock';
import { router } from '$lib/router';
import Run from './Run';
import { click, findByText, openRoute, q, teardownRoute, until } from './routeTestHarness.testing';

afterEach(teardownRoute);

describe('deleting a run from its page', () => {
  it('replaces its history entry with the runs list', async () => {
    const api = new MockApi('normal', 0);
    const done = (await api.runs()).find((r) => r.status === 'completed')!;
    const go = vi.spyOn(router, 'go').mockImplementation(() => {});
    const { target } = openRoute(`/runs/${done.id}`, () => <Run />, { api, syncHistory: false });
    click(await until(() => q<HTMLButtonElement>('button[aria-label="More run actions"]', target), 'actions menu'));
    findByText(document, 'Delete run', '[role="menuitem"]')!.click();
    click(await until(() => findByText(document, /^Delete run/, 'dialog[open] button'), 'confirm'));
    await until(() => go.mock.calls.length > 0, 'navigation');
    expect(go).toHaveBeenCalledWith('/runs', { replace: true });
  });
});
