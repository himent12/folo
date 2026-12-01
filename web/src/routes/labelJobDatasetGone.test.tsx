// @vitest-environment happy-dom
// LabelJob dataset-presence tracking (#319/#335): removed datasets unlink cleanly without false "removed" states or wasted polls.
import { flush as flushSync } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { parse, router } from '$lib/router';
import LabelJob from './LabelJob';
import { deferred, useLabelDom } from './label/testHelpers';

const env = useLabelDom();
const realTimeout = globalThis.setTimeout.bind(globalThis);
let tests = 0;
afterEach(() => { tests++; });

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

const made = () => env.target.querySelector('[data-made]');
const link = () => made()?.querySelector('a[href^="#/datasets/"]');
const loaded = () => !!env.target.querySelector('h1') && !env.target.querySelector('[aria-busy="true"]');

async function open(ready: () => boolean, job = 'lb_51d0') {
  router.route = parse(`#/datasets/label/${job}`);
  env.open(LabelJob);
  await waitUntil(ready);
}

describe('a labeling job whose dataset was removed', () => {
  it('says the dataset was removed from FOLO and links nowhere', async () => {
    const ds = await env.api.createLabelDataset('lb_51d0', {});
    await env.api.deleteDataset(ds.id);
    await open(() => !!made()?.textContent?.includes('removed'));
    expect(made()?.textContent).toBe('made a dataset, since removed from FOLO');
    expect(link()).toBeNull();
    expect(made()?.querySelector('[title]')?.getAttribute('title')).toMatch(/no longer registered in FOLO\. Its files stay/);
  });

  it('links nowhere and calls nothing removed while the datasets load', async () => {
    const ds = await env.api.createLabelDataset('lb_51d0', {});
    const datasets = env.api.datasets.bind(env.api);
    const held = deferred();
    vi.spyOn(env.api, 'datasets').mockImplementation(async () => (await held.promise, datasets()));
    await open(() => !!made());
    expect(made()?.textContent).toBe('made a dataset');
    expect(link()).toBeNull();
    held.resolve();
    await waitUntil(() => !!link());
    expect(link()?.getAttribute('href')).toBe(`#/datasets/${ds.id}`);
    expect(made()?.textContent).toBe(`made ${ds.name}`);
  });

  it('stops linking after one poll without the dataset, and a failed read after it changes nothing', async () => {
    vi.useFakeTimers();
    const ds = await env.api.createLabelDataset('lb_51d0', {});
    const real = env.api.datasets.bind(env.api);
    let good = Infinity;
    const reads = vi.spyOn(env.api, 'datasets').mockImplementation(async () => {
      if (reads.mock.calls.length > good) throw new ApiError(503, 'unavailable', 'The server is busy.');
      return real();
    });
    await open(() => !!link());
    await env.api.deleteDataset(ds.id);
    good = reads.mock.calls.length + 1;
    await vi.advanceTimersByTimeAsync(5000);
    await waitUntil(() => !!made()?.textContent?.includes('removed'));
    expect(reads).toHaveBeenCalledTimes(good);
    await vi.advanceTimersByTimeAsync(5000);
    expect(reads.mock.calls.length).toBeGreaterThan(good);
    flushSync();
    expect(made()?.textContent).toBe('made a dataset, since removed from FOLO');
    expect(link()).toBeNull();
  });

  it.each([
    ['a job that is not found', 'lb_gone', () => !!env.target.textContent?.includes('Labeling job not found')],
    ['a job that made no dataset', 'lb_51d0', loaded],
  ])('reads the datasets list at most once and never polls for %s', async (_, job, ready) => {
    vi.useFakeTimers();
    const reads = vi.spyOn(env.api, 'datasets');
    await open(ready, job);
    const atLoad = reads.mock.calls.length;
    expect(atLoad).toBeLessThanOrEqual(1);
    await vi.advanceTimersByTimeAsync(15_000);
    expect(made()).toBeNull();
    expect(reads).toHaveBeenCalledTimes(atLoad);
  });

  it('never calls a dataset made in another tab removed: the list is read again for it', async () => {
    vi.useFakeTimers();
    const reads = vi.spyOn(env.api, 'datasets');
    const jobReads = vi.spyOn(env.api, 'labelJob');
    const rendered = Date.now();
    await open(loaded);
    await waitUntil(() => jobReads.mock.calls.length >= 2);
    await vi.advanceTimersByTimeAsync(100);
    expect(made()).toBeNull();
    const shown: string[] = [];
    const before = reads.mock.calls.length;
    const ds = await env.api.createLabelDataset('lb_51d0', {});
    await waitUntil(() => (shown.push(made()?.textContent ?? ''), !!link() || Date.now() - rendered >= 4900), 1);
    expect(link(), 'linked by the read for it, before any poll').not.toBeNull();
    expect(reads.mock.calls.length).toBeGreaterThan(before);
    expect(made()?.textContent).toBe(`made ${ds.name}`);
    expect(shown.some((t) => t.includes('removed'))).toBe(false);
  });

  it('never calls a dataset removed when the read for it fails', async () => {
    vi.useFakeTimers();
    const ds = await env.api.createLabelDataset('lb_51d0', {});
    const real = env.api.datasets.bind(env.api);
    let reads = 0;
    let failing = true;
    vi.spyOn(env.api, 'datasets').mockImplementation(async () => {
      reads++;
      if (reads === 1) return (await real()).filter((d) => d.id !== ds.id);
      if (failing) throw new ApiError(503, 'unavailable', 'The server is busy.');
      return real();
    });
    const shown: string[] = [];
    const look = () => (flushSync(), shown.push(made()?.textContent ?? ''), shown.at(-1)!);
    await open(() => !!look() && reads >= 2);
    await vi.advanceTimersByTimeAsync(0);
    expect([look(), link()]).toEqual(['made a dataset', null]);
    await vi.advanceTimersByTimeAsync(5000);
    expect(reads).toBeGreaterThanOrEqual(3);
    expect(look()).toBe('made a dataset');
    failing = false;
    await vi.advanceTimersByTimeAsync(5000);
    await waitUntil(() => !!look() && !!link());
    expect(made()?.textContent).toBe(`made ${ds.name}`);
    expect(shown.some((t) => t.includes('removed'))).toBe(false);
  });
});
