// @vitest-environment happy-dom
// A run that ended without training (v-shell N7, v-data-runs N3) and a failed run's Check dataset link (#335).
import { flush as flushSync } from 'fw';
import { afterEach, describe, expect, it } from 'vitest';
import { ApiError } from '$lib/api/client';
import { MockApi } from '$lib/api/mock';
import type { Run as RunT, Step } from '$lib/api/types';
import Run from './Run';
import { deferred, openRoute, q, qa, teardownRoute, until } from './routeTestHarness.testing';

afterEach(teardownRoute);

async function open(
  change: Partial<RunT>,
  steps: Step[] = [],
  loaded = (t: HTMLElement) => !!q('.metrics .never', t),
  prep: (api: MockApi) => void = () => {},
) {
  const api = new MockApi('normal', 0);
  const done = (await api.runs()).find((r) => r.status === 'completed')!;
  const run: RunT = { ...done, epoch: 0, step: 0, best: null, model_id: null, ...change };
  api.run = async () => run;
  api.runMetrics = async () => ({ steps, epochs: [] });
  api.runLogs = async () => ({ lines: [{ t: '2026-11-11T10:00:00Z', level: 'error', message: 'dataset folder not found' }], total: 1 });
  prep(api);
  const { target } = openRoute(`/runs/${run.id}`, () => <Run />, { api, syncHistory: false });
  await until(() => loaded(target), 'run loaded');
  return { run, target };
}

describe('a run that ended without training', () => {
  it('failed or interrupted before first step: one line for metrics, no waiting panels, and no "during training"', async () => {
    const { run, target } = await open({ status: 'failed', error_code: 'data_error', error: "dataset folder 'D:/gone' not found" });
    const text = target.textContent ?? '';
    expect(q('.metrics', target)?.textContent?.trim()).toBe('No metrics: it ended before its first training step.');
    expect(text).not.toContain('Waiting for the first');
    expect(text).not.toContain('after the first epoch');
    expect(q('.metrics', target)?.textContent).not.toMatch(/mosaic/i);
    expect([q('#samples', target), q('#per-class', target), Boolean(q('#logs', target))]).toEqual([null, null, true]);
    expect(text).toContain('Failed before training started');
    expect(text).toContain(`The files of dataset ${run.dataset?.name ?? 'this run'} are missing or could not be read.`);
    expect(text).not.toContain('during training');

    const { target: tInt } = await open({ status: 'stopped', error_code: 'interrupted', error: null, started: null, finished: '2026-11-11T10:00:00Z' });
    expect(tInt.textContent).toContain('Interrupted: the server stopped before it started');
    expect(tInt.textContent).not.toContain('Waiting for the first');
    expect(q('#samples', tInt)).toBeNull();
  });

  it('stopped during its first epoch: readings that will never come say so, nothing waits for validation', async () => {
    const step: Step = { epoch: 1, step: 1, lr: 0, loss: { box: 4, cls: 6, dfl: 2.5, total: 12.5 }, imgs_per_s: 2, eta_s: 0, steps_per_epoch: 100, epochs: 10 };
    const { target } = await open({ status: 'stopped', error: null, epoch: 0, step: 1, steps_per_epoch: 100, epochs: 10 }, [step], (t) => (q('.metrics', t)?.textContent ?? '').includes('12.5'));
    const text = target.textContent ?? '';
    expect(text).toContain('Stopped during its first epoch');
    for (const s of ['Waiting for the first', 'after the first epoch', 'appear after the first validation']) expect(text).not.toContain(s);
    expect(text).toContain('not validated');
    expect(text).toContain('No samples: it ended before its first validation.');
  });
});

describe("a failed run's Check dataset", () => {
  const failed = { status: 'failed', error_code: 'data_error', error: "dataset folder 'D:/gone' not found" } as const;
  const check = (t: HTMLElement) => qa<HTMLElement>('.c-acts a', t).find((a) => a.textContent?.trim() === 'Check dataset');
  const shown = (t: HTMLElement) => !!q('.c-acts', t);

  it('offers Check dataset while delayed or unreadable, and withdraws it once removed', async () => {
    const held = deferred();
    let reads = 0;
    const { run, target } = await open(failed, [], shown, (api) => {
      const datasets = api.datasets.bind(api);
      api.datasets = async () => (reads++, await held.promise, datasets());
    });
    expect(check(target)!.getAttribute('href')).toBe(`#/datasets/${run.config.dataset_id}`);
    held.resolve();
    await until(() => reads >= 1, 'datasets read');
    await held.promise;
    flushSync();
    expect(check(target)!.getAttribute('href')).toBe(`#/datasets/${run.config.dataset_id}`);

    const { target: tGone } = await open(failed, [], shown, (api) => { api.datasets = async () => []; });
    await until(() => !check(tGone), 'Check dataset withdrawn');

    let errReads = 0;
    const { target: tErr } = await open(failed, [], shown, (api) => {
      api.datasets = async () => { errReads++; throw new ApiError(503, 'unavailable', 'The server is busy.'); };
    });
    await until(() => errReads >= 1, 'failed datasets read');
    flushSync();
    expect(check(tErr)).toBeDefined();
  });
});
