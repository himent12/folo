// @vitest-environment happy-dom
// A run whose metrics fail to load (v-data-runs N9, v-shell N4): one error with one Retry on the metrics panel,
// derived panels wait quietly, and logs load independently.
import { afterEach, describe, expect, it } from 'vitest';
import { MockApi } from '$lib/api/mock';
import Run from './Run';
import { openRoute, q, qa, teardownRoute, until } from './routeTestHarness.testing';

afterEach(teardownRoute);

describe('a run whose metrics fail to load', () => {
  it('says so once, with one Retry, and still shows its log', async () => {
    const api = new MockApi('normal', 0);
    const done = (await api.runs()).find((r) => r.status === 'completed')!;
    let fail = true;
    const metrics = api.runMetrics.bind(api);
    api.runMetrics = (id, ...rest) => (fail ? Promise.reject(new Error('Boom.')) : metrics(id, ...rest));
    const { target } = openRoute(`/runs/${done.id}`, () => <Run />, { api, syncHistory: false });
    const retries = () => qa<HTMLButtonElement>('button', target).filter((b) => b.textContent?.trim() === 'Retry');
    await until(() => retries().length > 0 && q('#logs .line', target), 'error and log');

    expect(retries()).toHaveLength(1);
    expect(target.textContent?.match(/Boom\./g)).toHaveLength(1);
    expect(target.textContent).not.toContain('Could not load the log');
    expect(q('#samples', target)?.textContent).toContain("Samples show once the run's metrics load.");
    expect(q('#per-class', target)?.textContent).toContain("Per-class results show once the run's metrics load.");

    fail = false;
    retries()[0]!.click();
    await until(() => q('#per-class tbody tr', target), 'reloaded');
    expect(retries()).toHaveLength(0);
  });
});
