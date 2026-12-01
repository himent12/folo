// @vitest-environment happy-dom
// Consolidated Overview unit & component tests: helpers, datasetPresence, MachineFoot, and AlsoRunning.
import { flush, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import { Resource } from '$lib/api/resource';
import type { BenchEntry, Gpu, Run } from '$lib/api/types';
import type { ScoreContext } from '$lib/scoreSummary';
import { mountRoot, mountView, q, qa, readSource, resetSubcase, setupHub, teardownRoute, tickFake, until } from '../routeTestHarness.testing';
import { AlsoRunning, MachineFoot } from './LiveRunCard';
import { bestNote, datasetPresence, deviceLine, runGpu, slotRun, unrankedKinds, type DatasetPresence } from './newDatasets';

afterEach(teardownRoute);

describe('Overview pure helpers', () => {
  const run = (id: string, status: Run['status'], extra: Partial<Run> = {}) => ({ id, status, ...extra }) as unknown as Run;
  const devRun = (device: string, label: string) => ({ device: label, config: { device } }) as unknown as Pick<Run, 'device' | 'config'>;
  const ctx = (kind: ScoreContext['kind']): ScoreContext => ({ kind, datasetId: null, datasetName: null, split: null });
  const gpus: Gpu[] = [
    { ordinal: 0, name: 'NVIDIA GeForce RTX 4080 SUPER', backend: 'vulkan', memory_bytes: 16e9, util: 0.93 },
    { ordinal: 1, name: 'NVIDIA GeForce RTX 3060', backend: 'vulkan', memory_bytes: 12e9, util: 0.12 },
  ];

  it('selects training slot, builds bestNote footnotes, and matches run GPUs unambiguously', () => {
    expect(slotRun([run('a', 'completed'), run('b', 'running'), run('c', 'queued', { queue_position: 1 })])?.id).toBe('b');
    expect(slotRun([run('a', 'stopping'), run('c', 'queued', { queue_position: null })])?.id).toBe('a');
    expect(slotRun([run('a', 'queued', { queue_position: 1 }), run('b', 'queued', { queue_position: null })])?.id).toBe('b');
    expect(slotRun([run('a', 'queued', { queue_position: 2 }), run('b', 'queued', { queue_position: 1 })])?.id).toBe('b');
    expect(slotRun([run('a', 'completed'), run('b', 'queued')])?.id).toBe('b');
    expect([slotRun(undefined), slotRun([run('a', 'completed'), run('b', 'queued', { queue_position: 2 })]), slotRun([run('a', 'queued', { queue_position: null, cloud: {} as Run['cloud'] })])]).toEqual([undefined, undefined, undefined]);

    const why = 'evaluation split unknown';
    expect(bestNote({ more: 0, elsewhere: 0, unknown: 0, why })).toBe('');
    expect(bestNote({ more: 0, ...unrankedKinds([ctx('imported'), ctx('published')]), why })).toBe('2 models trained elsewhere (imported or downloaded) are not ranked.');
    expect(bestNote({ more: 14, ...unrankedKinds([ctx('published'), ctx('run')]), why })).toBe('14 more datasets in All models. 1 model trained elsewhere (imported or downloaded) is not ranked. 1 model not ranked: evaluation split unknown.');
    expect(bestNote({ more: 1, elsewhere: 0, unknown: 2, why: 'could not load runs' })).toBe('1 more dataset in All models. 2 models not ranked: could not load runs.');

    expect([runGpu(devRun('cpu', 'AMD Ryzen 9 7950X (cpu)'), gpus), deviceLine(devRun('cpu', 'AMD Ryzen 9 7950X (cpu)'), gpus)]).toEqual([null, 'Ryzen 9 7950X (CPU)']);
    expect([runGpu(devRun('gpu:1', 'NVIDIA GeForce RTX 3060 (vulkan)'), gpus)?.ordinal, deviceLine(devRun('gpu:1', 'NVIDIA GeForce RTX 3060 (vulkan)'), gpus)]).toEqual([1, 'RTX 3060 · GPU 12% busy']);
    expect([runGpu(devRun('auto', 'NVIDIA GeForce RTX 4080 SUPER (vulkan)'), gpus)?.ordinal, runGpu(devRun('auto', 'Some other adapter'), gpus), runGpu(devRun('gpu:7', 'x'), gpus)]).toEqual([0, null, null]);
  });
});

describe('datasetPresence', () => {
  type List = { id: string }[];
  interface Call { resolve: (v: List) => void; reject: (e: unknown) => void; }

  function setupPresence(initial: string[]) {
    vi.useFakeTimers();
    setupHub('normal');
    const calls: Call[] = [];
    const ids = signal<string[]>(initial);
    let presence!: (id: string) => DatasetPresence;
    mountRoot(() => {
      const datasets = new Resource<List>(() => new Promise<List>((resolve, reject) => void calls.push({ resolve, reject })), { poll: 5000 });
      presence = datasetPresence(datasets, () => ids.get());
    });
    flush();
    const last = () => calls.at(-1)!;
    const settle = (ms = 0) => vi.advanceTimersByTimeAsync(ms);
    return {
      calls, ids, last, settle,
      at: (id: string) => (flush(), presence(id)),
      ok: async (list: string[]) => { last().resolve(list.map((id) => ({ id }))); await settle(); },
      fail: async () => { last().reject(new Error('503')); await settle(); },
    };
  }

  it('tracks unknown -> registered -> removed transitions and ignores stale or failed reads', async () => {
    const t1 = setupPresence([]);
    await t1.settle();
    t1.ids.set(['ds_a', 'ds_b']);
    expect([t1.at('ds_a'), t1.at('ds_b'), t1.calls.length]).toEqual(['unknown', 'unknown', 1]);
    await t1.ok(['ds_a']);
    expect([t1.at('ds_a'), t1.at('ds_b'), t1.calls.length]).toEqual(['registered', 'unknown', 2]);
    await t1.ok(['ds_a']);
    expect(t1.at('ds_b')).toBe('removed');

    resetSubcase();
    const t2 = setupPresence(['ds_a']);
    await t2.settle();
    await t2.ok(['ds_a', 'ds_b']);
    expect([t2.at('ds_a'), t2.calls.length]).toEqual(['registered', 1]);
    t2.ids.set(['ds_a', 'ds_b']);
    expect(t2.at('ds_b')).toBe('registered');
    await t2.settle();
    expect(t2.calls).toHaveLength(1);

    resetSubcase();
    const t3 = setupPresence(['ds_a']);
    await t3.settle();
    for (const c of t3.calls) c.reject(new Error('503'));
    await t3.settle();
    expect(t3.at('ds_a')).toBe('unknown');
    await t3.settle(5000); await t3.ok(['ds_a']);
    expect(t3.at('ds_a')).toBe('registered');
    await t3.settle(5000);
    expect(t3.at('ds_a')).toBe('registered');
    const polls = t3.calls.length;
    await t3.ok([]);
    expect([t3.at('ds_a'), t3.calls.length]).toEqual(['removed', polls]);

    // Never calls a newly discovered id removed on failure or from an earlier in-flight read; keeps last good state on later failure.
    resetSubcase();
    const t4 = setupPresence(['ds_old']);
    await t4.settle(); await t4.ok([]); await t4.ok([]);
    expect(t4.at('ds_old')).toBe('removed');
    const before = t4.calls.length;
    t4.ids.set(['ds_new']); flush();
    expect(t4.calls.length).toBe(before + 1);
    await t4.fail();
    expect(t4.at('ds_new')).toBe('unknown');
    await t4.settle(5000); expect(t4.calls.length).toBe(before + 2);
    await t4.settle(5000); expect(t4.calls.length).toBe(before + 2);
    await t4.ok(['ds_new']);
    expect(t4.at('ds_new')).toBe('registered');

    resetSubcase();
    const t5 = setupPresence([]);
    await t5.settle(); await t5.ok([]); await t5.settle(5000);
    const early = t5.last();
    t5.ids.set(['ds_new']); flush();
    expect(t5.last()).toBe(early);
    early.resolve([]); await t5.settle();
    expect(t5.at('ds_new')).toBe('unknown');
    expect(t5.last()).not.toBe(early);
    await t5.ok(['ds_new']);
    expect(t5.at('ds_new')).toBe('registered');

    resetSubcase();
    const t6 = setupPresence(['ds_a', 'ds_b']);
    await t6.settle(); await t6.ok(['ds_a']); await t6.ok(['ds_a']);
    expect([t6.at('ds_a'), t6.at('ds_b')]).toEqual(['registered', 'removed']);
    await t6.settle(5000); await t6.fail();
    expect([t6.at('ds_a'), t6.at('ds_b')]).toEqual(['registered', 'removed']);
  });
});

describe('MachineFoot', () => {
  async function mountFoot(edit: (r: Run) => Run = (r) => r, fakeTimers = false) {
    if (fakeTimers) vi.useFakeTimers();
    const api = setupHub('normal');
    const base = (await api.runs()).find((r) => r.status === 'running')!;
    const run = signal<Run>(edit(base));
    const sysSpy = vi.spyOn(api, 'system');
    const { target } = mountView(() => <MachineFoot run={run.get()} />);
    return { target, base, run, sysSpy };
  }

  it('shows GPU only for matched local adapter, omits GPU on CPU/unmatched, and never polls on cloud runs', async () => {
    const f1 = await mountFoot((r) => ({ ...r, config: { ...r.config, device: 'gpu:0' } }));
    const el1 = await until(() => q('.foot', f1.target), 'foot');
    expect([qa('.meter', el1).length, /^GPU · /.test(q('.meter .m-label', el1)?.textContent ?? ''), q('.meter .m-bar', el1) !== null]).toEqual([3, true, true]);

    resetSubcase();
    const f2 = await mountFoot((r) => ({ ...r, device: 'cpu', config: { ...r.config, device: 'auto' } }));
    const el2 = await until(() => q('.foot', f2.target), 'cpu foot');
    expect([qa('.meter', el2).length, /^CPU · \d+ threads$/.test(q('.meter .m-label', el2)?.textContent ?? '')]).toEqual([2, true]);

    resetSubcase();
    const f3 = await mountFoot((r) => ({ ...r, device: 'Some Other GPU (vulkan)', config: { ...r.config, device: 'gpu:99' } }));
    const el3 = await until(() => q('.foot', f3.target), 'unmatched foot');
    expect([qa('.meter', el3).length, /GPU/.test(el3.textContent ?? '')]).toEqual([2, false]);

    resetSubcase();
    const f4 = await mountFoot((r) => ({ ...r, cloud: { provider: 'runpod' } as unknown as Run['cloud'] }), true);
    await tickFake(6500);
    expect([q('.foot', f4.target), f4.sysSpy.mock.calls.length]).toEqual([null, 0]);

    resetSubcase();
    const f5 = await mountFoot((r) => r, true);
    await tickFake(2100);
    expect(q('.foot', f5.target)).not.toBeNull();
    const callsBefore = f5.sysSpy.mock.calls.length;
    expect(callsBefore).toBeGreaterThanOrEqual(2);
    f5.run.set({ ...f5.base, cloud: { provider: 'runpod' } as unknown as Run['cloud'] });
    flush();
    expect(q('.foot', f5.target)).toBeNull();
    await tickFake(6500);
    expect(f5.sysSpy.mock.calls.length).toBe(callsBefore);
  });
});

describe('AlsoRunning', () => {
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
    setupHub(api);
    vi.useFakeTimers();
    const { target } = mountView(() => <AlsoRunning system={system} />);
    await tickFake();
    return {
      api, target,
      rows: () => qa('.activity li', target),
      detail: () => q('.activity .detail', target),
      note: () => q('.activity .refresh-note', target),
      stale: () => q('.activity .stale-notice', target),
    };
  }

  it('preserves progress on transient errors, handles partial/404/501/top-level failures, and keeps wrap CSS', async () => {
    let fail = false;
    const a1 = await mountAlso(async (api) => {
      const [bench] = await api.benches();
      const [entry] = await api.benchEntries(bench!.id);
      api.benches = async () => [{ ...bench!, active: true }];
      api.benchEntries = async () => { if (fail) throw new ApiError(503, 'unavailable', 'busy'); return [runningEntry(entry!, 'folo-n-best', 1479, 3219)]; };
    });
    expect([a1.detail()?.textContent, a1.note()]).toEqual(['folo-n-best · 45%', null]);
    fail = true; await tickFake(5000);
    expect([a1.detail()?.textContent, a1.detail()?.classList.contains('truncate'), a1.note()?.textContent, a1.note()?.classList.contains('truncate'), a1.note()?.hasAttribute('data-fact'), a1.note()?.getAttribute('data-refresh-failed')]).toEqual(['folo-n-best · 45%', true, 'Refresh failed', false, true, 'true']);
    expect(a1.target.textContent).not.toContain('An entry or a loop is running');
    fail = false; await tickFake(5000);
    expect([a1.detail()?.textContent, a1.note()]).toEqual(['folo-n-best · 45%', null]);

    resetSubcase();
    let failLoop = false;
    let bName = '';
    const a2 = await mountAlso(async (api) => {
      const { bench, runningLoop } = await benchWithLoop(api);
      bName = bench.name;
      api.benches = async () => [{ ...bench, active: true }];
      api.benchLoops = async () => { if (failLoop) throw new ApiError(500, 'internal', 'boom'); return [runningLoop]; };
    });
    expect([a2.detail()?.textContent, a2.note()]).toEqual([`Labeling for gen 1 · ${bName}`, null]);
    failLoop = true; await tickFake(5000);
    expect([a2.detail()?.textContent, a2.note()?.textContent, a2.note()?.classList.contains('truncate')]).toEqual([`Labeling for gen 1 · ${bName}`, 'Refresh failed', false]);
    const src = readSource('src/routes/overview/LiveRunCard.tsx');
    for (const cssRule of ['grid-template-columns: 112px fit-content(45%) minmax(0, 1fr) auto;', 'flex-wrap: wrap;', 'white-space: normal;']) expect(src).toContain(cssRule);

    resetSubcase();
    const a3 = await mountAlso(async (api) => {
      const [bench] = await api.benches();
      api.benches = async () => [{ ...bench!, active: true }];
      api.benchEntries = async () => { throw new ApiError(503, 'unavailable', 'entries down'); };
      api.benchLoops = async () => { throw new ApiError(503, 'unavailable', 'loops down'); };
    });
    expect([a3.detail(), a3.note()?.textContent, a3.note()?.getAttribute('data-refresh-failed')]).toEqual([null, 'Could not refresh benchmark activity', 'true']);

    resetSubcase();
    let mode: 'entries-fail-loop-ok' | 'both-fail-with-prior-loop' | 'entry-ok-loops-fail' = 'entries-fail-loop-ok';
    const a4 = await mountAlso(async (api) => {
      const { bench, runningLoop } = await benchWithLoop(api);
      bName = bench.name;
      const [entry] = await api.benchEntries(bench.id);
      api.benches = async () => [{ ...bench, active: true }];
      api.benchEntries = async () => { if (mode === 'entry-ok-loops-fail') return [runningEntry(entry!, 'folo-s-best', 25, 100)]; throw new ApiError(503, 'unavailable', 'entries down'); };
      api.benchLoops = async () => { if (mode === 'entries-fail-loop-ok') return [runningLoop]; throw new ApiError(503, 'unavailable', 'loops down'); };
    });
    expect([a4.rows().length, a4.rows()[0]!.querySelector('.refresh-note')?.textContent, a4.rows()[1]!.querySelector('.detail')?.textContent, a4.rows()[1]!.querySelector('.refresh-note')]).toEqual([2, 'Could not refresh benchmark entries', `Labeling for gen 1 · ${bName}`, null]);
    mode = 'both-fail-with-prior-loop'; await tickFake(5000);
    expect([a4.rows().length, a4.rows()[0]!.querySelector('.refresh-note')?.textContent, a4.rows()[1]!.querySelector('.refresh-note')?.textContent]).toEqual([2, 'Could not refresh benchmark entries', 'Refresh failed']);
    a4.api.benchLoops = async () => { throw new ApiError(404, 'not_found', 'gone'); };
    mode = 'entry-ok-loops-fail'; await tickFake(5000);
    expect([a4.rows().length, a4.rows()[0]!.querySelector('.detail')?.textContent, a4.rows()[0]!.querySelector('.refresh-note')]).toEqual([1, 'folo-s-best · 25%', null]);
    a4.api.benchLoops = async () => { throw new ApiError(503, 'unavailable', 'loops down'); };
    await tickFake(5000);
    expect([a4.rows().length, a4.rows()[0]!.querySelector('.detail')?.textContent, a4.rows()[0]!.querySelector('.refresh-note')?.textContent]).toEqual([1, 'folo-s-best · 25%', 'Could not refresh loops']);

    resetSubcase();
    let missing = false;
    const a5 = await mountAlso(async (api) => {
      const { bench, runningLoop } = await benchWithLoop(api);
      const [entry] = await api.benchEntries(bench.id);
      api.benches = async () => [{ ...bench, active: true }];
      api.benchEntries = async () => { if (missing) throw new ApiError(404, 'not_found', 'removed'); return [runningEntry(entry!, 'folo-n-best', 50, 100)]; };
      api.benchLoops = async () => { if (missing) throw new ApiError(501, 'not_implemented', 'no loops'); return [runningLoop]; };
    });
    expect(a5.rows()).toHaveLength(2);
    missing = true; await tickFake(5000);
    expect([a5.rows().length, a5.detail()?.textContent, a5.note()]).toEqual([1, 'An entry or a loop is running', null]);

    resetSubcase();
    let [failBenches, failJobs, activeJob] = [true, true, false];
    const a6 = await mountAlso(async (api) => {
      const [bench] = await api.benches();
      const [job] = await api.labelJobs();
      api.benches = async () => { if (failBenches) throw new ApiError(503, 'unavailable', 'benches down'); return [{ ...bench!, active: false }]; };
      api.labelJobs = async () => {
        if (failJobs) throw new ApiError(503, 'unavailable', 'jobs down');
        return activeJob ? [{ ...job!, status: 'running', run: { ...job!.run!, finished: null, total: 40, done: 12 } }] : [];
      };
    });
    expect([a6.stale()?.textContent, a6.stale()?.getAttribute('data-refresh-failed')]).toEqual(['Could not refresh labeling jobs and benchmarks', 'true']);
    const fakeOffline = signal(true);
    const offlineSpy = vi.spyOn(hub, 'offline', 'get').mockImplementation(() => fakeOffline.get());
    await tickFake(5000);
    expect(q('.activity', a6.target)).toBeNull();
    fakeOffline.set(false); flush();
    expect(a6.stale()?.textContent).toBe('Could not refresh labeling jobs and benchmarks');
    offlineSpy.mockRestore();
    [failBenches, failJobs, activeJob] = [false, false, true]; await tickFake(5000);
    expect([a6.rows().length, a6.note(), a6.stale()]).toEqual([1, null, null]);
    failJobs = true; await tickFake(5000);
    expect([q('.activity li .refresh-note', a6.target)?.textContent, a6.stale()]).toEqual(['Refresh failed', null]);
    [failJobs, activeJob, failBenches] = [false, false, true]; await tickFake(5000);
    expect([a6.rows().length, a6.stale()?.textContent]).toEqual([0, 'Could not refresh benchmarks']);
    failBenches = false; await tickFake(5000);
    expect(q('.activity', a6.target)).toBeNull();
  });
});
