// @vitest-environment happy-dom
// LabelJob dataset-presence tracking (#319/#335): removed datasets unlink cleanly without false "removed" states or wasted polls.
import { flush as flushSync } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { MockApi } from '$lib/api/mock';
import LabelJob from './LabelJob';
import { deferred, openRoute, q, resetSubcase, setupHub, stubDialogEnv, teardownRoute, tickFake, unmountViews } from './routeTestHarness.testing';

let api: MockApi;
const realTimeout = globalThis.setTimeout.bind(globalThis);
let tests = 0;

beforeEach(() => {
  stubDialogEnv();
  api = setupHub('normal');
});
afterEach(() => {
  tests++;
  teardownRoute();
});

async function waitUntil(holds: () => boolean, step = 10): Promise<void> {
  const mine = tests;
  for (;;) {
    if (tests !== mine) return new Promise<void>(() => {});
    flushSync();
    if (holds()) return;
    if (vi.isFakeTimers()) await vi.advanceTimersByTimeAsync(step);
    await new Promise((r) => realTimeout(r, vi.isFakeTimers() ? 0 : step));
  }
}

const made = (t: HTMLElement) => q('[data-made]', t);
const link = (t: HTMLElement) => {
  const m = made(t);
  return m ? q('a[href^="#/datasets/"]', m) : null;
};
const loaded = (t: HTMLElement) => !!q('h1', t) && !q('[aria-busy="true"]', t);

async function open(ready: (t: HTMLElement) => boolean, job = 'lb_51d0') {
  const res = openRoute(`/datasets/label/${job}`, () => <LabelJob />, { syncHistory: false });
  await waitUntil(() => ready(res.target));
  return res;
}

describe('a labeling job whose dataset was removed', () => {
  it('unlinks removed datasets, waits cleanly while loading, and holds state across 503 after poll removal', async () => {
    const ds = await api.createLabelDataset('lb_51d0', {});
    await api.deleteDataset(ds.id);
    const { target } = await open((t) => !!made(t)?.textContent?.includes('removed'));
    expect([made(target)?.textContent, link(target)]).toEqual(['made a dataset, since removed from FOLO', null]);
    expect(q('[title]', made(target)!)?.getAttribute('title')).toMatch(/no longer registered in FOLO\. Its files stay/);

    // Delayed datasets list calls nothing removed while loading, then links once loaded.
    const ds2 = await api.createLabelDataset('lb_51d0', {});
    const datasets = api.datasets.bind(api);
    const held = deferred();
    const dsSpy = vi.spyOn(api, 'datasets').mockImplementation(async () => (await held.promise, datasets()));
    const { target: t2 } = await open((t) => !!made(t));
    expect([made(t2)?.textContent, link(t2)]).toEqual(['made a dataset', null]);
    held.resolve();
    await waitUntil(() => !!link(t2));
    expect([link(t2)?.getAttribute('href'), made(t2)?.textContent]).toEqual([`#/datasets/${ds2.id}`, `made ${ds2.name}`]);
    dsSpy.mockRestore();

    // Removed after open: unlinks on next poll and stays unlinked across subsequent 503 failures.
    resetSubcase();
    stubDialogEnv();
    vi.useFakeTimers();
    const real = api.datasets.bind(api);
    let good = Infinity;
    const reads = vi.spyOn(api, 'datasets').mockImplementation(async () => {
      if (reads.mock.calls.length > good) throw new ApiError(503, 'unavailable', 'The server is busy.');
      return real();
    });
    const { target: t3 } = await open((t) => !!link(t));
    await api.deleteDataset(ds2.id);
    good = reads.mock.calls.length + 1;
    await tickFake(5000);
    await waitUntil(() => !!made(t3)?.textContent?.includes('removed'));
    expect(reads).toHaveBeenCalledTimes(good);
    await tickFake(5000);
    expect(reads.mock.calls.length).toBeGreaterThan(good);
    expect([made(t3)?.textContent, link(t3)]).toEqual(['made a dataset, since removed from FOLO', null]);
  });

  it.each([
    ['a job that is not found', 'lb_gone', (t: HTMLElement) => !!t.textContent?.includes('Labeling job not found')],
    ['a job that made no dataset', 'lb_51d0', loaded],
  ])('reads datasets list at most once and never polls for %s', async (_label, job, ready) => {
    vi.useFakeTimers();
    const reads = vi.spyOn(api, 'datasets');
    const { target } = await open(ready, job);
    const atLoad = reads.mock.calls.length;
    expect(atLoad).toBeLessThanOrEqual(1);
    await tickFake(15_000);
    expect([made(target), reads.mock.calls.length]).toEqual([null, atLoad]);
  });

  it('re-reads datasets for a dataset created in another tab and never calls it removed when re-read fails', async () => {
    vi.useFakeTimers();
    const real = api.datasets.bind(api);
    const reads = vi.spyOn(api, 'datasets');
    const jobReads = vi.spyOn(api, 'labelJob');
    const rendered = Date.now();
    const { target } = await open(loaded);
    await waitUntil(() => jobReads.mock.calls.length >= 2);
    await tickFake(100);
    expect(made(target)).toBeNull();
    const shown: string[] = [];
    const before = reads.mock.calls.length;
    const ds = await api.createLabelDataset('lb_51d0', {});
    await waitUntil(() => (shown.push(made(target)?.textContent ?? ''), !!link(target) || Date.now() - rendered >= 4900), 1);
    expect([Boolean(link(target)), reads.mock.calls.length > before, made(target)?.textContent, shown.some((t) => t.includes('removed'))]).toEqual([
      true, true, `made ${ds.name}`, false,
    ]);

    // Failed re-read keeps "made a dataset" (never "removed") and recovers once server returns.
    unmountViews();
    let count = 0;
    let failing = true;
    reads.mockImplementation(async () => {
      count++;
      if (count === 1) return (await real()).filter((d) => d.id !== ds.id);
      if (failing) throw new ApiError(503, 'unavailable', 'The server is busy.');
      return real();
    });
    const shown2: string[] = [];
    const look = (t: HTMLElement) => (flushSync(), shown2.push(made(t)?.textContent ?? ''), shown2.at(-1)!);
    const { target: t2 } = await open((t) => !!look(t) && count >= 2);
    await tickFake();
    expect([look(t2), link(t2)]).toEqual(['made a dataset', null]);
    await tickFake(5000);
    expect([count >= 3, look(t2)]).toEqual([true, 'made a dataset']);
    failing = false;
    await tickFake(5000);
    await waitUntil(() => !!look(t2) && !!link(t2));
    expect([made(t2)?.textContent, shown2.some((t) => t.includes('removed'))]).toEqual([`made ${ds.name}`, false]);
  });
});
