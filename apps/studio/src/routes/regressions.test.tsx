// @vitest-environment happy-dom
// Consolidated Sprint 12–14 & Round 14 playtest regressions: holdWhile guards, router/chart/ZoomStage/queueState hygiene,
// Live* null-id/outage/501 handling, capability-gated 501 suppression, Benchmarks/LabelJobs URL sync, and overlay/rowNav/fadeScroll guards.
import { effect, flush, signal, tick } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError, type Api, type BenchEventHandlers } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { LiveRun } from '$lib/api/live';
import { LiveBench } from '$lib/api/liveBench';
import { LiveLabelJob } from '$lib/api/liveLabel';
import { MockApi } from '$lib/api/mock';
import { Resource } from '$lib/api/resource';
import type { Bench, BenchEntry, LabelImage, LabelJob as LabelJobType, Run, SystemInfo } from '$lib/api/types';
import Histogram from '$lib/charts/Histogram.tsx';
import LineChart from '$lib/charts/LineChart';
import { logDomain, niceDomain } from '$lib/charts/domain';
import { downsample } from '$lib/charts/downsample';
import { yExtentOf } from '$lib/charts/lineAxes';
import { pickNearest } from '$lib/charts/lineHover';
import { parse, router } from '$lib/router';
import CommandPalette from '$lib/shell/CommandPalette';
import { fadeScroll } from '$lib/ui/fadeScroll';
import { rowNav } from '$lib/ui/rowNav';
import { toast } from '$lib/ui/toast';
import Benchmark from './Benchmark';
import BenchCompare from './BenchCompare';
import BenchEntryPage from './BenchEntry';
import BenchLoop from './BenchLoop';
import Benchmarks from './Benchmarks';
import LabelJob from './LabelJob';
import LabelJobs from './LabelJobs';
import RunCompare from './RunCompare';
import Runs from './Runs';
import * as benchListState from './bench/listState';
import NewBenchDialog from './bench/NewBenchDialog';
import * as labelListState from './label/listState';
import ZoomStage, { clampPan, zoomToward } from './playground/ZoomStage';
import { queueState } from './run/queueState';
import {
  btn, click, deferred, fireKey, flushMicro, hostEl, mountRoot, mountView, onTeardown, openRoute, paletteItems,
  q, qa, readSource, resetSubcase, saveRouteState, setupHub, stubAnimationFrames, stubDialogEnv, stubMatchMedia,
  stubResizeObserver, teardownRoute, tickFake, typeIn, unmountViews, until,
} from './routeTestHarness.testing';

const MOCK_SYS = { version: '0.1.0-mock', features: ['queue_control'], device: { kind: 'cpu', name: 'CPU' }, workspace: '/tmp/mock', disk_free_bytes: 1_000_000_000 } as unknown as SystemInfo;

function spyMockServerApi() {
  const err501 = <T,>(): Promise<T> => Promise.reject(new ApiError(501, 'not_implemented', 'Not implemented in mock mode'));
  const calls = {
    labelJobs: vi.fn<() => Promise<LabelJobType[]>>(err501), labelAgents: vi.fn(err501), labelJob: vi.fn(err501),
    labelImages: vi.fn(err501), labelLogs: vi.fn(err501), labelEvents: vi.fn(() => () => {}),
    benches: vi.fn(err501), bench: vi.fn(err501), benchEntries: vi.fn(err501), benchLoops: vi.fn(err501),
    benchEvents: vi.fn(() => () => {}), benchCatalog: vi.fn(err501),
    datasets: vi.fn(() => Promise.resolve([])), models: vi.fn(() => Promise.resolve([])), runs: vi.fn(() => Promise.resolve([])),
    system: vi.fn(() => Promise.resolve(MOCK_SYS)),
  };
  return { api: { mock: false, ...calls } as unknown as Api, calls };
}

beforeEach(() => { stubDialogEnv(); stubMatchMedia(false); });
afterEach(teardownRoute);

describe('Sprint 12–13: holdWhile guards, cross-bench isolation, router/charts/ZoomStage NaN guards, and queueState rollback', () => {
  it('guards outgoing router.location in RunCompare & LabelJob, isolates Benchmark removeEntry, and ignores Runs announce after unmount', async () => {
    const api = setupHub('normal'), realRuns = api.runs.bind(api), [holdRuns, runsSettled] = [deferred(), deferred()];
    vi.spyOn(api, 'runs').mockImplementation(async () => (await holdRuns.promise, realRuns().finally(() => runsSettled.resolve())));
    router.go('/runs/compare?ids=missing_run_id', { replace: true }); flush();
    const { unmount } = mountView(() => <RunCompare />);
    const hold1 = signal(true), unhold1 = router.holdWhile((to) => hold1.get() && to.path === '/datasets');
    onTeardown(unhold1);
    router.go('/datasets'); flush();
    expect([router.location.path, router.route.path]).toEqual(['/datasets', '/runs/compare']);
    holdRuns.resolve(); await runsSettled.promise; await flushMicro(6);
    expect(router.location.path).toBe('/datasets');
    hold1.set(false); flush(); expect(router.route.path).toBe('/datasets');
    unhold1(); unmount();

    const api2 = setupHub('normal'), jobs = await api2.labelJobs();
    const idleJob = jobs.find((j) => j.status === 'idle' && j.counts.pending + j.counts.failed > 0) ?? jobs.find((j) => j.status === 'idle')!;
    const realLJ = api2.labelJob.bind(api2);
    vi.spyOn(api2, 'labelJob').mockImplementation(async (id) => {
      const j = await realLJ(id);
      return id === idleJob.id && j.counts.pending + j.counts.failed === 0 ? { ...j, counts: { ...j.counts, pending: 2, images: Math.max(j.counts.images, 2) } } : j;
    });
    const [holdSave, saveSettled] = [deferred(), deferred()], realUpd = api2.updateLabelJob.bind(api2);
    const updSpy = vi.spyOn(api2, 'updateLabelJob').mockImplementation(async (id, p) => (await holdSave.promise, realUpd(id, p).finally(() => saveSettled.resolve())));
    const startSpy = vi.spyOn(api2, 'startLabeling');
    router.go(`/datasets/label/${idleJob.id}`, { replace: true }); flush();
    const { target } = mountView(() => <LabelJob />);
    const ta = await until(() => q<HTMLTextAreaElement>('textarea', target), 'instructions');
    const startBtn = await until(() => qa<HTMLButtonElement>('button', target).find((b) => /^Label \d+ image/i.test(b.textContent?.trim() ?? '') && !b.disabled), 'start button');
    typeIn(ta, `${ta.value} extra`); click(startBtn); await until(() => updSpy.mock.calls.length === 1, 'update');
    const hold2 = signal(true); onTeardown(router.holdWhile((to) => hold2.get() && to.path === '/models'));
    router.go('/models'); flush();
    holdSave.resolve(); await saveSettled.promise; await flushMicro(6);
    expect(startSpy).not.toHaveBeenCalled(); hold2.set(false); flush();

    // Benchmark removeEntry cross-benchmark isolation & Runs unmount announce hygiene
    const api3 = setupHub('normal');
    const withEntries = (await Promise.all((await api3.benches()).map(async (b) => ({ bench: b, entries: await api3.benchEntries(b.id) })))).filter((x) => x.entries.length > 0);
    const [[b1, b2], [victim, b2Target]] = [[withEntries[0]!.bench, withEntries[1]!.bench], [withEntries[0]!.entries[0]!, withEntries[1]!.entries[0]!]];
    const realEntries = api3.benchEntries.bind(api3), [holdDel, delSettled] = [deferred(), deferred()], realDel = api3.deleteBenchEntry.bind(api3);
    vi.spyOn(api3, 'benchEntries').mockImplementation(async (bid) => (await realEntries(bid)).map((e, i) => (bid === b2.id && i === 0 ? { ...e, id: victim.id } : e)));
    vi.spyOn(api3, 'deleteBenchEntry').mockImplementation(async (bid, eid) => (await holdDel.promise, realDel(bid, eid).finally(() => delSettled.resolve())));
    router.go(`/benchmarks/${b1.id}`, { replace: true }); flush();
    const { target: tB, unmount: umB } = mountView(() => <Benchmark />);
    const openDel = async (name: string) => {
      click(await until(() => q<HTMLButtonElement>(`button[aria-haspopup="menu"][aria-label*="${name}"]`, tB), `menu ${name}`));
      click(await until(() => qa<HTMLElement>('[role="menuitem"]', tB).find((el) => /Delete/i.test(el.textContent ?? '')), 'delete item'));
      return until(() => qa<HTMLButtonElement>('dialog[open] button').find((b) => /Delete/i.test(b.textContent ?? '')), 'confirm delete');
    };
    click(await openDel(victim.name));
    router.go(`/benchmarks/${b2.id}`, { replace: true }); flush();
    await until(() => q('h1', tB)?.textContent?.includes(b2.name) && tB.textContent?.includes(b2Target.name), 'b2');
    await openDel(b2Target.name);
    holdDel.resolve(); await delSettled.promise; await flushMicro(6);
    expect([Boolean(q('dialog[open]')), tB.textContent?.includes(b2Target.name)]).toEqual([true, true]);
    umB();

    router.go('/runs?q=no_such_run_xyz', { replace: true }); flush();
    const { target: tRuns, unmount: umRuns } = mountView(() => <Runs />);
    const clearBtn = () => qa<HTMLButtonElement>('button', tRuns).find((b) => /Clear filters|Show all runs/i.test(b.textContent ?? ''));
    click(await until(clearBtn, 'first clear'));
    router.go('/runs?q=still_no_such_run_xyz', { replace: true }); flush();
    click(await until(clearBtn, 'second clear')); umRuns(); await flushMicro(6);
    expect(tRuns.innerHTML).toBe('');
  });

  it('handles router no-op/hashchange guards, sanitizes non-finite chart/ZoomStage inputs, and guards queueState rollback', async () => {
    saveRouteState(); history.replaceState(null, '', '/'); router.route = parse('');
    const seen: string[] = [], unguard = router.guard((to) => (seen.push(to.path), true));
    onTeardown(unguard);
    const [pushSpy, replaceSpy] = [vi.spyOn(history, 'pushState'), vi.spyOn(history, 'replaceState')];
    router.go('/'); expect([seen, pushSpy.mock.calls.length]).toEqual([[], 0]);
    router.go('/runs', { replace: true }); expect(seen).toEqual(['/runs']);
    seen.length = 0; replaceSpy.mockClear();
    let effectRuns = 0; const trigger = signal(0);
    mountRoot(() => effect(() => { trigger.get(); effectRuns++; router.go('/runs', { replace: true }); }));
    flush(); expect([effectRuns, seen, replaceSpy.mock.calls.length]).toEqual([1, [], 0]);
    router.go('/datasets', { replace: true }); flush(); expect(effectRuns).toBe(1);
    unguard(); router.go('/runs', { replace: true });
    const goSpy = vi.spyOn(history, 'go').mockImplementation(() => {});
    onTeardown(router.guard((_to, proceed) => (proceed(), false)));
    history.replaceState(null, '', '#/datasets'); window.dispatchEvent(new HashChangeEvent('hashchange'));
    expect([router.route.name, goSpy.mock.calls.length]).toEqual(['datasets', 0]);

    const ext = niceDomain(-1e308, 1e308), rev = logDomain(100, 1);
    const [xScale, yScale] = [(v: number) => v * 10, (v: number) => 100 - v * 100];
    const pts = Array.from({ length: 96 }, (_, i) => ({ x: i, y: i === 2 ? 5 : 1 })); pts[1] = { x: Number.NaN, y: 100 };
    const sampled = downsample(pts, 10), z1 = zoomToward({ z: 2, tx: 10, ty: -5 }, Number.NaN, 100, 100, 400, 300);
    expect([
      Number.isFinite(ext.domain[0]) && Number.isFinite(ext.domain[1]) && ext.ticks.every(Number.isFinite),
      logDomain(0.1, Number.POSITIVE_INFINITY), logDomain(Number.NaN, 10), rev[0] < rev[1],
      pickNearest(() => true, () => true, [{ id: 'solo', label: 'solo', color: '#f00', points: [{ x: 3, y: 0.7 }] }], xScale, yScale, 30, 30, 12),
      pickNearest(() => true, () => true, [{ id: 's', label: 's', color: '#0f0', points: [{ x: Number.NaN, y: 1 }, { x: 2, y: Number.POSITIVE_INFINITY }, { x: 5, y: 0.4 }] }], xScale, yScale, 50, 60, 12),
      sampled.some((p) => p.x === 2 && p.y === 5) && sampled.every((p) => Number.isFinite(p.x) && Number.isFinite(p.y)),
      yExtentOf(undefined, [{ id: 's', label: 's', color: '#f00', points: pts }], false)[1] < 10,
      clampPan(Number.NaN, 400, 2), clampPan(10, Number.POSITIVE_INFINITY, 2), clampPan(10, 400, Number.NaN),
      Number.isFinite(z1.z) && Number.isFinite(z1.tx) && Number.isFinite(z1.ty),
      zoomToward({ z: Number.NaN, tx: Number.NaN, ty: Number.NaN }, 2, Number.NaN, 50, 400, 300),
    ]).toEqual([true, [0.1, 1], [0.1, 1], true, 'solo', 's', true, true, 0, 0, 0, true, { z: 2, tx: 0, ty: 0 }]);

    const { target } = mountView(() => (
      <div>
        <LineChart label="Loss" yLog xDomain={[1, 2]} markers={[{ x: 1, y: 0, label: 'invalid-log-y' }]} series={[
          { id: 'a', label: 'train', color: 'var(--chart-1)', points: [{ x: Number.NaN, y: 1 }, { x: 1, y: 0.5 }, { x: 2, y: 0.25 }] },
          { id: 'band', label: 'band', color: 'var(--chart-2)', points: [{ x: 1, y: 0.5 }, { x: 2, y: 0.25 }], lower: [{ x: 1, y: 0 }, { x: 2, y: 0.1 }] },
        ]} />
        <Histogram label="Empty hist" edges={[]} counts={[]} marker={{ x: 0.5, label: 'median' }} />
        <div class="dirty-hist"><Histogram label="Dirty hist" edges={[0, 0.5, 1, 1.5]} counts={[Number.NaN, -3, 4]} marker={{ x: Number.NaN, label: 'bad' }} /></div>
      </div>
    ), { flush: false });
    for (const el of qa('.plot, .hist', target)) { Object.defineProperty(el, 'clientWidth', { value: 400, configurable: true }); el.dispatchEvent(new Event('resize')); }
    flush();
    expect([qa('svg[aria-roledescription=chart]', target).length, target.innerHTML.includes('NaN'), target.innerHTML.includes('Infinity')]).toEqual([3, false, false]);
    const [lineSvg, lineSpoken] = [q<SVGSVGElement>('.chart svg[aria-roledescription=chart]', target)!, q('.chart [aria-live]', target)!];
    for (const [key, want] of [['Home', '0.5'], ['End', '0.25']] as const) {
      fireKey(lineSvg, key); await tick(); await Promise.resolve(); flush();
      expect([lineSpoken.textContent?.includes(want), lineSpoken.textContent?.includes('NaN')]).toEqual([true, false]);
    }
    const [dirtySvg, readout] = [q<SVGSVGElement>('.dirty-hist svg', target)!, q('.dirty-hist .readout', target)!];
    dirtySvg.dispatchEvent(new FocusEvent('focus'));
    fireKey(dirtySvg, 'Home'); flush(); expect([readout.textContent?.includes('0 boxes'), readout.textContent?.includes('NaN')]).toEqual([true, false]);
    fireKey(dirtySvg, 'ArrowRight'); flush(); expect([readout.textContent?.includes('0 boxes'), readout.textContent?.includes('-3')]).toEqual([true, false]);

    // queueState rollback safety against late refresh & SSE confirmation
    const setupQueue = async (opts: { runsPoll: (mk: (id: string, pos: number) => Run) => Run[]; onSecondRun: (id: string, mk: (id: string, pos: number) => Run) => Promise<Run> }) => {
      const api = setupHub('normal'), sample = (await api.runs())[0]!;
      const mk = (id: string, pos: number): Run => ({ ...sample, id, name: id, status: 'queued', queue_position: pos });
      const [initial, poll, moveGate] = [[mk('r1', 1), mk('r2', 2)], opts.runsPoll(mk), deferred<never>()];
      vi.spyOn(api, 'moveRun').mockReturnValue(moveGate.promise);
      let emitQueue!: (ev: { position: number; waiting: number }) => void;
      vi.spyOn(api, 'runEvents').mockImplementation((_id, h) => ((emitQueue = (ev) => h.queue?.(ev)), () => {}));
      vi.spyOn(api, 'runMetrics').mockResolvedValue({ steps: [], epochs: [] });
      vi.spyOn(api, 'runLogs').mockResolvedValue({ lines: [], total: 0 });
      vi.spyOn(api, 'runs').mockResolvedValue(poll);
      vi.spyOn(api, 'system').mockResolvedValue({ features: ['queue_control'] } as unknown as SystemInfo);
      let runCall = 0;
      const runSpy = vi.spyOn(api, 'run').mockImplementation((id) => (++runCall === 1 ? Promise.resolve(mk(id, 2)) : opts.onSecondRun(id, mk)));
      let live!: LiveRun, state!: ReturnType<typeof queueState>, others!: Resource<Run[]>;
      mountRoot(() => {
        live = new LiveRun(() => 'r2'); others = new Resource(() => api.runs()); others.set(initial);
        const sys = new Resource(() => Promise.resolve({ features: ['queue_control'] } as unknown as SystemInfo)); sys.set({ features: ['queue_control'] } as unknown as SystemInfo);
        state = queueState({ run: () => live.run, live, others, system: sys });
      });
      await until(() => live.run?.id === 'r2' && live.run?.queue_position === 2, 'r2 pos 2');
      return { mk, initial, poll, moveGate, emitQueue: (ev: { position: number; waiting: number }) => emitQueue(ev), runSpy, live, state, others };
    };
    resetSubcase();
    const refreshGate = deferred<Run>(); let refreshAsked = false;
    const h = await setupQueue({ runsPoll: (mk) => [mk('r1', 1), mk('r2', 2), mk('r3', 3)], onSecondRun: () => ((refreshAsked = true), refreshGate.promise) });
    const pending = h.state.move({ action: 'up' });
    expect([h.live.run?.queue_position, h.others.data?.find((r) => r.id === 'r2')?.queue_position]).toEqual([1, 1]);
    h.others.set(h.poll); h.emitQueue({ position: 3, waiting: 3 });
    h.moveGate.reject(new ApiError(500, 'err', 'server failed'));
    await pending; await until(() => refreshAsked, 'detail refresh');
    h.emitQueue({ position: 4, waiting: 4 }); refreshGate.resolve(h.mk('r2', 3));
    await flushMicro(2); expect([h.others.data !== h.initial, h.others.data?.length, h.live.run?.queue_position]).toEqual([true, 3, 4]);

    resetSubcase();
    const h2 = await setupQueue({ runsPoll: (mk) => [mk('r2', 1), mk('r1', 2)], onSecondRun: (id, mk) => Promise.resolve(mk(id, 1)) });
    const p2 = h2.state.move({ action: 'up' }); h2.emitQueue({ position: 1, waiting: 2 });
    h2.moveGate.reject(new ApiError(503, 'network', 'dropped')); await p2; await flushMicro(2);
    expect([h2.live.run?.queue_position, h2.runSpy.mock.calls.length]).toEqual([1, 2]);
  });
});

describe('Sprint 14 & Round 14 playtest: Live* hygiene, 501 suppression, URL sync, ZoomStage, CommandPalette, rowNav, and fadeScroll', () => {
  it('resets Live* stores on null id, preserves snapshots across outage, treats 501 as terminal, and rejects stale put/act', async () => {
    const api = setupHub(new MockApi('normal', 0), { features: ['vision_bench', 'agent_labeling'], bumpEpoch: true });
    const [runs, benches, jobs] = await Promise.all([api.runs(), api.benches(), api.labelJobs()]);
    const [runId, benchId, jobId] = [signal<string | null>(runs[0]!.id), signal<string | null>(benches[0]!.id), signal<string | null>(jobs[0]!.id)];
    const [benchSpy, jobSpy] = [vi.spyOn(api, 'bench'), vi.spyOn(api, 'labelJob')];
    let liveRun!: LiveRun, liveBench!: LiveBench, liveJob!: LiveLabelJob;
    mountRoot(() => { liveRun = new LiveRun(() => runId.get()); liveBench = new LiveBench(() => benchId.get()); liveJob = new LiveLabelJob(() => jobId.get()); });
    flush();
    await until(() => liveRun.run?.id === runs[0]!.id && liveBench.bench?.id === benches[0]!.id && liveJob.job?.id === jobs[0]!.id, 'loaded');
    const [bCalls, jCalls] = [benchSpy.mock.calls.length, jobSpy.mock.calls.length];
    for (const feat of [null, ['vision_bench', 'agent_labeling']] as const) {
      hub.features = feat; flush();
      expect([liveBench.bench?.id, liveJob.job?.id, benchSpy.mock.calls.length, jobSpy.mock.calls.length]).toEqual([benches[0]!.id, jobs[0]!.id, bCalls, jCalls]);
    }
    const staleMarkJob = liveJob.mark();
    runId.set(null); benchId.set(null); jobId.set(null); flush();
    liveJob.put([{ id: 'stale_img', name: 'stale.jpg' } as unknown as LabelImage], staleMarkJob);
    expect([
      [liveRun.run, liveRun.steps, liveRun.connection, liveRun.loading],
      [liveBench.bench, liveBench.entries, liveBench.connection, liveBench.loading],
      [liveJob.job, liveJob.images, liveJob.connection, liveJob.loading],
    ]).toEqual([[undefined, [], 'idle', false], [undefined, [], 'idle', false], [undefined, [], 'idle', false]]);

    // LiveBench clears #heard on switch & rejects stale act()/putEntry()
    unmountViews();
    let handlers: BenchEventHandlers = {};
    const mkBench = (id: string, name: string) => ({ id, name, entries: 0 }) as unknown as Bench;
    const mkEntry = (id: string, status: BenchEntry['status']) =>
      ({ id, bench_id: 'bn_1', name: id, status, created: '2026-11-09T10:00:00Z', score: null, progress: { done: 0, total: 10, condition: null, severity: null } }) as unknown as BenchEntry;
    setupHub({
      mock: false, bench: (id: string) => Promise.resolve(mkBench(id, `name-${id}`)),
      benchEntries: () => Promise.resolve([]), benchLoops: () => Promise.resolve([]),
      benchEvents: (_id: string, h: BenchEventHandlers) => ((handlers = h), () => {}),
    } as unknown as Api, { mode: 'live' });
    const id = signal<string | null>('bn_1'); let live!: LiveBench;
    mountRoot(() => { live = new LiveBench(() => id.get()); }); flush();
    await until(() => live.bench?.id === 'bn_1', 'bn_1');
    const stale = deferred<Bench>(), staleAct = live.act(() => stale.promise), staleMark = live.mark();
    handlers.entry?.(mkEntry('shared_e', 'stopped')); id.set(null); flush();
    live.putEntry(mkEntry('stale_after_null', 'queued'), staleMark); expect(live.entries).toEqual([]);
    id.set('bn_2'); flush(); await until(() => live.bench?.id === 'bn_2', 'bn_2');
    id.set('bn_1'); flush(); await until(() => live.bench?.id === 'bn_1', 'bn_1');
    stale.resolve(mkBench('bn_1', 'stale-overwrite')); await staleAct;
    live.putEntry(mkEntry('stale_after_switch', 'queued'), staleMark);
    expect([live.bench?.name, live.entries]).toEqual(['name-bn_1', []]);
    live.putEntry(mkEntry('shared_e', 'queued'), live.mark()); expect(live.entries.map((e) => e.id)).toEqual(['shared_e']);

    // Terminal 501 stops polling & closes SSE
    unmountViews(); vi.useFakeTimers();
    const { api: a501, calls: c501 } = spyMockServerApi();
    const [unsubB, unsubL] = [vi.fn(), vi.fn()];
    c501.benchEvents.mockImplementation(() => unsubB); c501.labelEvents.mockImplementation(() => unsubL);
    setupHub(a501, { mode: 'live', features: null, bumpEpoch: true });
    let lb501!: LiveBench, ll501!: LiveLabelJob;
    mountRoot(() => { lb501 = new LiveBench(() => 'bn_501'); ll501 = new LiveLabelJob(() => 'lj_501'); }); flush();
    await tickFake(15_000);
    expect([c501.bench.mock.calls.length, c501.labelJob.mock.calls.length, unsubB.mock.calls.length, unsubL.mock.calls.length, lb501.error instanceof ApiError, ll501.error instanceof ApiError]).toEqual([1, 1, 1, 1, true, true]);
  });

  it('suppresses 501 fetches when features are absent and syncs Benchmarks/LabelJobs URL + palette + holdWhile Back', async () => {
    vi.useFakeTimers();
    const { api, calls } = spyMockServerApi();
    setupHub(api, { mode: 'live', features: ['queue_control'], bumpEpoch: true });
    const { target } = openRoute('/datasets/label', () => <LabelJobs />);
    await tickFake(11_000);
    expect([calls.labelJobs.mock.calls.length, calls.labelAgents.mock.calls.length, target.textContent?.includes('cannot label')]).toEqual([0, 0, true]);

    const toastInfo = vi.spyOn(toast, 'info');
    openRoute('/datasets/label/lj_1?image=img_1', () => <LabelJob />); await tickFake(11_000);
    for (const fn of [calls.labelJob, calls.labelImages, calls.labelAgents, calls.labelEvents, calls.datasets, toastInfo]) expect(fn).not.toHaveBeenCalled();
    expect(router.location.query.get('image')).toBe('img_1');

    let rejectJobs!: (e: unknown) => void;
    calls.labelJobs.mockImplementation(() => new Promise<LabelJobType[]>((_, rej) => (rejectJobs = rej)));
    const { target: tWait } = openRoute('/datasets/label', () => <LabelJobs />);
    expect(calls.labelJobs).not.toHaveBeenCalled();
    calls.system.mockResolvedValue({ ...MOCK_SYS, features: ['queue_control', 'agent_labeling'] });
    hub.features = ['queue_control', 'agent_labeling']; hub.epoch++; flush();
    expect([calls.labelJobs.mock.calls.length, tWait.textContent?.includes('No labeling jobs yet')]).toEqual([1, false]);
    rejectJobs(new ApiError(500, 'internal', 'boom')); await tickFake();
    expect([tWait.textContent?.includes('No labeling jobs yet'), tWait.textContent?.includes('Retry')]).toEqual([false, true]);

    const legacy = spyMockServerApi(); legacy.calls.system.mockRejectedValue(new ApiError(503, 'unavailable', 'slow'));
    setupHub(legacy.api, { mode: 'live', features: null, bumpEpoch: true });
    const { target: tLeg } = openRoute('/datasets/label', () => <LabelJobs />); await tickFake(16_000);
    expect([legacy.calls.labelJobs.mock.calls.length, tLeg.textContent?.includes('cannot label')]).toEqual([1, true]);

    resetSubcase(); stubDialogEnv(); stubMatchMedia(false);
    const b = spyMockServerApi();
    setupHub(b.api, { mode: 'live', features: ['queue_control'], bumpEpoch: true });
    for (const [path, renderPage] of [['/benchmarks/bn_3c90', () => <Benchmark />], ['/benchmarks/bn_3c90/entries/en_1', () => <BenchEntryPage />], ['/benchmarks/bn_3c90/loops/lp_1', () => <BenchLoop />], ['/benchmarks/bn_3c90/compare?entries=en_1,en_2', () => <BenchCompare />]] as [string, () => JSX.Element][]) {
      openRoute(path, renderPage); await flushMicro(2);
    }
    for (const fn of [b.calls.bench, b.calls.benchEntries, b.calls.benchLoops, b.calls.benchEvents, b.calls.benchCatalog, b.calls.labelJobs, b.calls.labelAgents]) expect(fn).not.toHaveBeenCalled();

    unmountViews();
    const d = spyMockServerApi();
    setupHub(d.api, { mode: 'live', features: ['queue_control', 'vision_bench'], bumpEpoch: true });
    const open = signal(false);
    const { target: tDlg } = mountView(() => <NewBenchDialog bind:open={open} />); await Promise.resolve();
    expect([d.calls.datasets.mock.calls.length, d.calls.labelJobs.mock.calls.length]).toEqual([0, 0]);
    open.set(true); flush(); await until(() => d.calls.datasets.mock.calls.length === 1, 'datasets fetched');
    expect([d.calls.labelJobs.mock.calls.length, btn(tDlg, /A labeling job/).disabled]).toEqual([0, true]);

    // Benchmarks & LabelJobs listState, palette, and holdWhile Back restoration
    resetSubcase(); stubDialogEnv(); stubMatchMedia(false); setupHub('normal', { features: null, bumpEpoch: true });
    expect([
      benchListState.readState(new URLSearchParams('')), benchListState.readState(new URLSearchParams('source=bogus&sort=nope&dir=sideways')),
      benchListState.readState(new URLSearchParams('source=active&sort=name')),
      benchListState.writeState({ filter: 'dataset', sort: 'leader', dir: 'desc', q: 'fast' }, new URLSearchParams('new=1&source=all')),
      benchListState.writeState(benchListState.DEFAULT_STATE),
      benchListState.emptyFilterSummary({ filter: 'active', q: 'haze' }), labelListState.emptyFilterSummary({ filter: 'failed', q: 'bolt' }),
    ]).toEqual([
      benchListState.DEFAULT_STATE, benchListState.DEFAULT_STATE, { filter: 'active', sort: 'name', dir: 'asc', q: '' },
      'new=1&source=dataset&q=fast&sort=leader&dir=desc', '', 'No running benchmarks match "haze".', 'No failed labeling jobs match "bolt".',
    ]);
    const { target: tB } = openRoute('/benchmarks?source=dataset&q=no-match-xyz', () => <Benchmarks />);
    await until(() => tB.textContent?.includes('No dataset benchmarks match "no-match-xyz".'), 'bench empty');
    click(btn(tB, 'Clear filters')); expect([router.location.path, router.location.query.toString()]).toEqual(['/benchmarks', '']);
    click(btn(tB, 'Leader', 'thead th button')); expect([router.location.query.get('sort'), router.location.query.get('dir')]).toEqual(['leader', 'desc']);

    const { target: tL } = openRoute('/datasets/label?new=1&status=idle&q=no-match-xyz', () => <LabelJobs />);
    await until(() => tL.textContent?.includes('No idle labeling jobs match "no-match-xyz".'), 'label empty');
    expect([router.location.query.get('new'), router.location.query.get('status'), router.location.query.get('q')]).toEqual([null, 'idle', 'no-match-xyz']);

    unmountViews();
    const items = paletteItems();
    router.route = parse('#/benchmarks?source=dataset&q=coco&sort=leader&dir=desc');
    history.replaceState(history.state, '', '#/benchmarks?source=dataset&q=coco&sort=leader&dir=desc');
    items.find((i) => i.id === 'bench-new')!.run();
    expect([router.location.name, router.location.query.get('new'), router.location.query.get('source'), router.location.query.get('q'), router.location.query.get('sort')]).toEqual(['benchmarks', '1', 'dataset', 'coco', 'leader']);
    router.route = parse('#/datasets/label?status=active&q=bus');
    history.replaceState(history.state, '', '#/datasets/label?status=active&q=bus');
    items.find((i) => i.id === 'label-new')!.run();
    expect([router.location.name, router.location.query.get('new'), router.location.query.get('status'), router.location.query.get('q')]).toEqual(['label-jobs', '1', 'active', 'bus']);

    onTeardown(router.holdWhile((to) => to.name === 'benchmark' || to.name === 'label-job'));
    for (const [renderPage, listPath, detailPath] of [[() => <Benchmarks />, '/benchmarks?q=before', '/benchmarks/bn_slow'], [() => <LabelJobs />, '/datasets/label?q=before', '/datasets/label/lj_slow']] as [() => JSX.Element, string, string][]) {
      const { target: tH } = openRoute(listPath, renderPage);
      const input = q<HTMLInputElement>('input[type="search"]', tH)!;
      expect(input.value).toBe('before');
      router.route = parse(`#${detailPath}`); flush(); typeIn(input, 'after'); expect(input.value).toBe('after');
      router.route = parse(`#${listPath}`); flush(); expect(input.value).toBe('before');
    }
  });

  it('guards ZoomStage drags, CommandPalette reopen, rowNav overlays/popovers, Leaderboard desktop widths, and fadeScroll RAF', async () => {
    const onBoxClick = vi.fn();
    const { target, unmount: unmountZoom } = mountView(() => <ZoomStage resetKey="img_1"><div class="det-box" style="width: 200px; height: 200px" onclick={onBoxClick}>canvas</div></ZoomStage>);
    const [stage, box] = [q<HTMLDivElement>('.zoom-stage', target)!, q<HTMLDivElement>('.det-box', target)!];
    stage.getBoundingClientRect = () => ({ left: 0, top: 0, width: 400, height: 300, right: 400, bottom: 300, x: 0, y: 0, toJSON() {} });
    const [zoomIn, zoomOut] = [q<HTMLButtonElement>('button[aria-label="Zoom in"]', target)!, q<HTMLButtonElement>('button[aria-label="Zoom out"]', target)!];
    const startDrag = (id: number, dx = 30) => { box.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, button: 0, pointerId: id, clientX: 100, clientY: 100 })); stage.dispatchEvent(new PointerEvent('pointermove', { bubbles: true, buttons: 1, pointerId: id, clientX: 100 + dx, clientY: 120 })); flush(); };
    const releaseClick = (id: number, x = 140, y = 120) => { box.dispatchEvent(new PointerEvent('pointerup', { bubbles: true, button: 0, pointerId: id, clientX: x, clientY: y })); box.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true })); };

    click(zoomIn); expect(stage.classList.contains('zoomed')).toBe(true);
    startDrag(1); expect(stage.classList.contains('panning')).toBe(true);
    window.dispatchEvent(new Event('blur')); flush(); expect(stage.classList.contains('panning')).toBe(false);
    startDrag(2, 40);
    const bubbled = vi.fn(); window.addEventListener('keydown', bubbled); fireKey(window, 'Escape'); window.removeEventListener('keydown', bubbled); flush();
    expect([stage.classList.contains('panning'), bubbled.mock.calls.length]).toEqual([false, 0]);
    releaseClick(2); expect(onBoxClick).not.toHaveBeenCalled();
    startDrag(3, 40); stage.dispatchEvent(new WheelEvent('wheel', { bubbles: true, cancelable: true, deltaY: -100, clientX: 140, clientY: 120 })); flush();
    expect(stage.classList.contains('panning')).toBe(false); releaseClick(3); expect(onBoxClick).not.toHaveBeenCalled();
    box.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, button: 0, pointerId: 4, clientX: 100, clientY: 100 })); releaseClick(4, 100, 100);
    expect(onBoxClick).toHaveBeenCalledTimes(1);
    zoomOut.focus(); while (!zoomOut.disabled) click(zoomOut); await Promise.resolve(); flush();
    expect([zoomOut.disabled, document.activeElement === zoomIn]).toEqual([true, true]);
    unmountZoom();

    const open = signal(true), { target: tPal, unmount: unmountPal } = mountView(() => <CommandPalette bind:open={open} onshortcuts={() => {}} />);
    const dialog = q<HTMLDialogElement>('dialog.palette', tPal)!;
    dialog.dispatchEvent(new Event('cancel', { cancelable: true })); expect([dialog.open, open.peek()]).toEqual([false, false]);
    open.set(true); flush(); dialog.dispatchEvent(new Event('close')); flush(); expect([dialog.open, open.peek()]).toEqual([true, true]);
    unmountPal();

    const t = hostEl('table'); t.innerHTML = '<tbody><tr data-row data-id="r0"><td>r0</td></tr><tr data-row data-id="r1"><td>r1</td></tr></tbody>';
    const rows = qa<HTMLTableRowElement>('tr', t), nav = rowNav(t); onTeardown(() => nav.destroy());
    for (const [attr, val] of [['role', 'menu'], ['class', 'info-pop open'], ['class', 'g-chord']] as [string, string][]) {
      const ov = hostEl('div'); ov.setAttribute(attr, val); (document.activeElement as HTMLElement | null)?.blur();
      fireKey(window, 'j'); expect(document.activeElement).not.toBe(rows[0]); ov.remove();
    }
    const tip = hostEl('div'); tip.setAttribute('popover', 'manual'); tip.setAttribute('role', 'tooltip');
    const infoPop = hostEl('div'); infoPop.setAttribute('popover', 'auto');
    let openEl: HTMLElement | null = tip;
    const origQS = document.querySelector.bind(document);
    vi.spyOn(document, 'querySelector').mockImplementation((sel: string) => (sel.includes(':popover-open') ? (openEl && openEl.matches(sel.replace(':popover-open', '')) ? openEl : null) : origQS(sel)));
    (document.activeElement as HTMLElement | null)?.blur(); fireKey(window, 'j'); expect(document.activeElement).toBe(rows[0]);
    openEl = infoPop; (document.activeElement as HTMLElement | null)?.blur(); fireKey(window, 'j'); expect(document.activeElement).not.toBe(rows[0]);

    const src = readSource('src/routes/bench/Leaderboard.tsx');
    expect([src.includes('container-type'), src.includes('@container')]).toEqual([false, false]);
    for (const w of ['width: 96px;', 'width: 188px;', 'width: 148px;', 'width: 100px;']) expect(src).toContain(w);
    expect(src.slice(src.indexOf('@media (max-width: 1279px)'))).not.toMatch(/\.board\s+th\.(map|ran|score)/);

    const ro = stubResizeObserver(), af = stubAnimationFrames(), el = hostEl('div');
    let scrollWidth = 300;
    Object.defineProperty(el, 'scrollWidth', { get: () => scrollWidth }); Object.defineProperty(el, 'clientWidth', { get: () => 300 });
    const handle = fadeScroll(el);
    expect([el.dataset.fade, el.hasAttribute('tabindex')]).toEqual([undefined, false]);
    scrollWidth = 500; ro.trigger(); ro.trigger();
    expect([af.raf.mock.calls.length, el.dataset.fade]).toEqual([1, undefined]);
    af.runFrames(16); expect([el.dataset.fade, el.tabIndex]).toEqual(['end', 0]);
    scrollWidth = 300; ro.trigger(); handle.destroy();
    expect([af.caf.mock.calls.length, af.size(), ro.disconnect.mock.calls.length]).toEqual([1, 0, 1]);
  });
});
