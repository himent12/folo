// @vitest-environment happy-dom
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { flush, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { render, type Rendered } from '../../../framework/testing';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { BenchEntry } from '$lib/api/types';
import AlsoRunning from './AlsoRunning';

let target: HTMLElement | undefined;
let view: Rendered | undefined;
let cleanups: Array<() => void> = [];

afterEach(() => {
  let firstErr: unknown;
  let hasErr = false;
  const run = (fn: () => void) => { try { fn(); } catch (e) { if (!hasErr) { firstErr = e; hasErr = true; } } };
  const prev = view;
  view = undefined;
  run(() => prev?.unmount());
  while (cleanups.length) run(cleanups.pop()!);
  run(() => target?.remove());
  target = undefined;
  run(() => vi.useRealTimers());
  run(() => vi.restoreAllMocks());
  if (hasErr) throw firstErr;
});

async function settle(ms = 0) {
  await vi.advanceTimersByTimeAsync(ms);
  for (let i = 0; i < 6; i++) { await vi.advanceTimersByTimeAsync(0); flush(); }
}

const runningEntry = (base: BenchEntry, name: string, done: number, total: number): BenchEntry => ({
  ...base, name, status: 'running', progress: { done, total, condition: null, severity: null },
});

async function benchWithLoop(api: MockApi) {
  const benches = await api.benches();
  const allLoops = await Promise.all(benches.map((b) => api.benchLoops(b.id)));
  const idx = allLoops.findIndex((l) => l.length > 0);
  const [bench, loop] = [benches[idx]!, allLoops[idx]![0]!];
  const gen1 = { ...loop.generations[0]!, generation: 1, labels: null, run_id: null, model_id: null, model_name: null, entry_id: null, score: null, map50_95: null, ci95: null };
  return { bench, runningLoop: { ...loop, status: 'running' as const, phase: 'labeling' as const, finished: null, verdict: null, generations: [loop.generations[0]!, gen1] } };
}

async function mountAlso(setup: (api: MockApi) => Promise<void> | void) {
  const api = new MockApi('normal', 0);
  const system = await api.system();
  const [origJobs, origCloud, origEntries, origLoops] = [api.labelJobs, api.cloudInstances, api.benchEntries, api.benchLoops];
  await setup(api);
  if (api.labelJobs === origJobs) api.labelJobs = async () => [];
  if (api.cloudInstances === origCloud) api.cloudInstances = async () => [];
  if (api.benchEntries === origEntries) api.benchEntries = async () => [];
  if (api.benchLoops === origLoops) api.benchLoops = async () => [];
  const [prevApi, prevMode, prevEpoch] = [hub.api, hub.mode, hub.epoch];
  cleanups.push(() => { hub.api = prevApi; hub.mode = prevMode; hub.epoch = prevEpoch; });
  hub.api = api;
  hub.mode = 'mock';
  vi.useFakeTimers();
  target = document.body.appendChild(document.createElement('div'));
  view = render(() => <AlsoRunning system={system} />, target);
  await settle();
  return {
    api,
    rows: () => [...target!.querySelectorAll('.activity li')],
    detail: () => target!.querySelector('.activity .detail'),
    note: () => target!.querySelector('.activity .refresh-note'),
    stale: () => target!.querySelector('.activity .stale-notice'),
  };
}

describe('AlsoRunning', () => {
  it('preserves last known entry progress and surfaces a non-truncating refresh note when polling benchEntries fails transiently', async () => {
    let fail = false;
    const { detail, note } = await mountAlso(async (api) => {
      const [bench] = await api.benches();
      const [entry] = await api.benchEntries(bench!.id);
      api.benches = async () => [{ ...bench!, active: true }];
      api.benchEntries = async () => { if (fail) throw new ApiError(503, 'unavailable', 'busy'); return [runningEntry(entry!, 'folo-n-best', 1479, 3219)]; };
    });
    expect([detail()?.textContent, note()]).toEqual(['folo-n-best · 45%', null]);

    fail = true;
    await settle(5000);
    expect([detail()?.textContent, detail()?.classList.contains('truncate'), note()?.textContent, note()?.classList.contains('truncate'), note()?.hasAttribute('data-fact'), note()?.getAttribute('data-refresh-failed')]).toEqual([
      'folo-n-best · 45%', true, 'Refresh failed', false, true, 'true',
    ]);
    expect(target!.textContent).not.toContain('An entry or a loop is running');

    fail = false;
    await settle(5000);
    expect([detail()?.textContent, note()]).toEqual(['folo-n-best · 45%', null]);
  });

  it('preserves a running loop row and renders refresh failed outside the ellipsized detail on phone widths', async () => {
    let fail = false;
    let benchName = '';
    const { detail, note } = await mountAlso(async (api) => {
      const { bench, runningLoop } = await benchWithLoop(api);
      benchName = bench.name;
      api.benches = async () => [{ ...bench, active: true }];
      api.benchLoops = async () => { if (fail) throw new ApiError(500, 'internal', 'boom'); return [runningLoop]; };
    });
    expect([detail()?.textContent, note()]).toEqual([`Labeling for gen 1 · ${benchName}`, null]);

    fail = true;
    await settle(5000);
    expect([detail()?.textContent, note()?.textContent, note()?.classList.contains('truncate')]).toEqual([`Labeling for gen 1 · ${benchName}`, 'Refresh failed', false]);
    expect(target!.textContent).not.toContain('An entry or a loop is running');

    const src = readFileSync(resolve(import.meta.dirname, 'AlsoRunning.tsx'), 'utf8');
    for (const cssRule of ['grid-template-columns: 112px fit-content(45%) minmax(0, 1fr) auto;', 'flex-wrap: wrap;', 'white-space: normal;']) expect(src).toContain(cssRule);
  });

  it('surfaces initial activity refresh failure instead of generic fallback when no prior detail exists', async () => {
    const { detail, note } = await mountAlso(async (api) => {
      const [bench] = await api.benches();
      api.benches = async () => [{ ...bench!, active: true }];
      api.benchEntries = async () => { throw new ApiError(503, 'unavailable', 'entries down'); };
      api.benchLoops = async () => { throw new ApiError(503, 'unavailable', 'loops down'); };
    });
    expect([detail(), note()?.textContent, note()?.getAttribute('data-refresh-failed')]).toEqual([null, 'Could not refresh benchmark activity', 'true']);
  });

  it('handles partial failures independently: entries fail while loop succeeds, and loops fail while entry succeeds', async () => {
    let mode: 'entries-fail-loop-ok' | 'both-fail-with-prior-loop' | 'entry-ok-loops-fail' = 'entries-fail-loop-ok';
    let benchName = '';
    const { api, rows } = await mountAlso(async (a) => {
      const { bench, runningLoop } = await benchWithLoop(a);
      benchName = bench.name;
      const [entry] = await a.benchEntries(bench.id);
      a.benches = async () => [{ ...bench, active: true }];
      a.benchEntries = async () => {
        if (mode === 'entry-ok-loops-fail') return [runningEntry(entry!, 'folo-s-best', 25, 100)];
        throw new ApiError(503, 'unavailable', 'entries down');
      };
      a.benchLoops = async () => { if (mode === 'entries-fail-loop-ok') return [runningLoop]; throw new ApiError(503, 'unavailable', 'loops down'); };
    });

    expect([rows().length, rows()[0]!.querySelector('.refresh-note')?.textContent, rows()[1]!.querySelector('.detail')?.textContent, rows()[1]!.querySelector('.refresh-note')]).toEqual([
      2, 'Could not refresh benchmark entries', `Labeling for gen 1 · ${benchName}`, null,
    ]);

    mode = 'both-fail-with-prior-loop';
    await settle(5000);
    expect([rows().length, rows()[0]!.querySelector('.refresh-note')?.textContent, rows()[1]!.querySelector('.refresh-note')?.textContent]).toEqual([2, 'Could not refresh benchmark entries', 'Refresh failed']);

    api.benchLoops = async () => { throw new ApiError(404, 'not_found', 'gone'); };
    mode = 'entry-ok-loops-fail';
    await settle(5000);
    expect([rows().length, rows()[0]!.querySelector('.detail')?.textContent, rows()[0]!.querySelector('.refresh-note')]).toEqual([1, 'folo-s-best · 25%', null]);

    api.benchLoops = async () => { throw new ApiError(503, 'unavailable', 'loops down'); };
    await settle(5000);
    expect([rows().length, rows()[0]!.querySelector('.detail')?.textContent, rows()[0]!.querySelector('.refresh-note')?.textContent]).toEqual([1, 'folo-s-best · 25%', 'Could not refresh loops']);
  });

  it('clears prior entries/loops on 404 or 501 without marking a refresh failure', async () => {
    let missing = false;
    const { rows, detail, note } = await mountAlso(async (api) => {
      const { bench, runningLoop } = await benchWithLoop(api);
      const [entry] = await api.benchEntries(bench.id);
      api.benches = async () => [{ ...bench, active: true }];
      api.benchEntries = async () => { if (missing) throw new ApiError(404, 'not_found', 'removed'); return [runningEntry(entry!, 'folo-n-best', 50, 100)]; };
      api.benchLoops = async () => { if (missing) throw new ApiError(501, 'not_implemented', 'no loops'); return [runningLoop]; };
    });
    expect(rows()).toHaveLength(2);
    missing = true;
    await settle(5000);
    expect([rows().length, detail()?.textContent, note()]).toEqual([1, 'An entry or a loop is running', null]);
  });

  it('surfaces top-level refresh failures on visible rows without duplicating the notice, when no rows are active, and on initial load', async () => {
    let [failBenches, failJobs, activeJob] = [true, true, false];
    const { rows, note, stale } = await mountAlso(async (api) => {
      const [bench] = await api.benches();
      const [job] = await api.labelJobs();
      api.benches = async () => { if (failBenches) throw new ApiError(503, 'unavailable', 'benches down'); return [{ ...bench!, active: false }]; };
      api.labelJobs = async () => {
        if (failJobs) throw new ApiError(503, 'unavailable', 'jobs down');
        return activeJob ? [{ ...job!, status: 'running', run: { ...job!.run!, finished: null, total: 40, done: 12 } }] : [];
      };
    });
    expect([stale()?.textContent, stale()?.getAttribute('data-refresh-failed')]).toEqual(['Could not refresh labeling jobs and benchmarks', 'true']);

    const fakeOffline = signal(true);
    const offlineSpy = vi.spyOn(hub, 'offline', 'get').mockImplementation(() => fakeOffline.get());
    await settle(5000);
    expect(target!.querySelector('.activity')).toBeNull();
    fakeOffline.set(false);
    flush();
    expect(stale()?.textContent).toBe('Could not refresh labeling jobs and benchmarks');
    offlineSpy.mockRestore();

    [failBenches, failJobs, activeJob] = [false, false, true];
    await settle(5000);
    expect([rows().length, note(), stale()]).toEqual([1, null, null]);

    failJobs = true;
    await settle(5000);
    expect([target!.querySelector('.activity li .refresh-note')?.textContent, stale()]).toEqual(['Refresh failed', null]);

    [failJobs, activeJob, failBenches] = [false, false, true];
    await settle(5000);
    expect([rows().length, stale()?.textContent]).toEqual([0, 'Could not refresh benchmarks']);

    failBenches = false;
    await settle(5000);
    expect(target!.querySelector('.activity')).toBeNull();
  });
});
