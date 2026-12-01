// @vitest-environment happy-dom
// Sprint 14 Round 14 playtest regressions: capability-gated 501 suppression, rowNav tooltip popover guard,
// Leaderboard monotonic desktop widths, and fadeScroll ResizeObserver RAF deferral.
import { flush, signal } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiError, type Api } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { LiveBench } from '$lib/api/liveBench';
import { LiveLabelJob } from '$lib/api/liveLabel';
import type { LabelImage, LabelJob as LabelJobType, SystemInfo } from '$lib/api/types';
import { router } from '$lib/router';
import { fadeScroll } from '$lib/ui/fadeScroll';
import { rowNav } from '$lib/ui/rowNav';
import { toast } from '$lib/ui/toast';
import Benchmark from './Benchmark';
import BenchCompare from './BenchCompare';
import BenchEntry from './BenchEntry';
import BenchLoop from './BenchLoop';
import LabelJob from './LabelJob';
import LabelJobs from './LabelJobs';
import NewBenchDialog from './bench/NewBenchDialog';
import {
  btn, fireKey, flushMicro, hostEl, mountRoot, mountView, onTeardown, openRoute, qa, readSource, resetSubcase,
  setupHub, stubAnimationFrames, stubDialogEnv, stubMatchMedia, stubResizeObserver, teardownRoute, tickFake, unmountViews, until,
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

describe('Round 14 playtest: capability gating, Live* outage/501 handling, rowNav, Leaderboard, and fadeScroll', () => {
  it('suppresses 501 fetches/polls on LabelJobs, LabelJob, Bench routes, and NewBenchDialog when features are absent', async () => {
    vi.useFakeTimers();
    const { api, calls } = spyMockServerApi();
    setupHub(api, { mode: 'live', features: ['queue_control'], bumpEpoch: true });

    const { target } = openRoute('/datasets/label', () => <LabelJobs />);
    await tickFake(11_000);
    expect([calls.labelJobs.mock.calls.length, calls.labelAgents.mock.calls.length, target.textContent?.includes('cannot label')]).toEqual([0, 0, true]);

    const toastInfo = vi.spyOn(toast, 'info');
    openRoute('/datasets/label/lj_1?image=img_1', () => <LabelJob />);
    await tickFake(11_000);
    for (const fn of [calls.labelJob, calls.labelImages, calls.labelAgents, calls.labelEvents, calls.datasets, toastInfo]) expect(fn).not.toHaveBeenCalled();
    expect(router.location.query.get('image')).toBe('img_1');

    // LabelJobs stays unread until support returns (no false empty state) and stops polling after legacy 501.
    let resolveJobs!: (v: LabelJobType[]) => void;
    let rejectJobs!: (e: unknown) => void;
    calls.labelJobs.mockImplementation(() => new Promise<LabelJobType[]>((res, rej) => ((resolveJobs = res), (rejectJobs = rej))));
    const { target: tWait } = openRoute('/datasets/label', () => <LabelJobs />);
    expect(calls.labelJobs).not.toHaveBeenCalled();
    calls.system.mockResolvedValue({ ...MOCK_SYS, features: ['queue_control', 'agent_labeling'] });
    hub.features = ['queue_control', 'agent_labeling']; hub.epoch++; flush();
    expect([calls.labelJobs.mock.calls.length, tWait.textContent?.includes('No labeling jobs yet')]).toEqual([1, false]);
    rejectJobs(new ApiError(500, 'internal', 'boom'));
    await tickFake();
    expect([tWait.textContent?.includes('No labeling jobs yet'), tWait.textContent?.includes('Retry'), typeof resolveJobs]).toEqual([false, true, 'function']);

    const legacy = spyMockServerApi();
    legacy.calls.system.mockRejectedValue(new ApiError(503, 'unavailable', 'slow'));
    setupHub(legacy.api, { mode: 'live', features: null, bumpEpoch: true });
    const { target: tLeg } = openRoute('/datasets/label', () => <LabelJobs />);
    await tickFake(16_000);
    expect([legacy.calls.labelJobs.mock.calls.length, tLeg.textContent?.includes('cannot label')]).toEqual([1, true]);

    // Bench routes issue zero 501 calls when lacking vision_bench; NewBenchDialog defers fetch until open.
    resetSubcase();
    stubDialogEnv();
    stubMatchMedia(false);
    const b = spyMockServerApi();
    setupHub(b.api, { mode: 'live', features: ['queue_control'], bumpEpoch: true });
    for (const [path, renderPage] of [
      ['/benchmarks/bn_3c90', () => <Benchmark />],
      ['/benchmarks/bn_3c90/entries/en_1', () => <BenchEntry />],
      ['/benchmarks/bn_3c90/loops/lp_1', () => <BenchLoop />],
      ['/benchmarks/bn_3c90/compare?entries=en_1,en_2', () => <BenchCompare />],
    ] as [string, () => JSX.Element][]) {
      openRoute(path, renderPage);
      await flushMicro(2);
    }
    for (const fn of [b.calls.bench, b.calls.benchEntries, b.calls.benchLoops, b.calls.benchEvents, b.calls.benchCatalog, b.calls.labelJobs, b.calls.labelAgents]) {
      expect(fn).not.toHaveBeenCalled();
    }

    unmountViews();
    const d = spyMockServerApi();
    setupHub(d.api, { mode: 'live', features: ['queue_control', 'vision_bench'], bumpEpoch: true });
    const open = signal(false);
    const { target: tDlg } = mountView(() => <NewBenchDialog bind:open={open} />);
    await Promise.resolve();
    expect([d.calls.datasets.mock.calls.length, d.calls.labelJobs.mock.calls.length]).toEqual([0, 0]);
    open.set(true); flush();
    await until(() => d.calls.datasets.mock.calls.length === 1, 'datasets fetched');
    expect([d.calls.labelJobs.mock.calls.length, btn(tDlg, /A labeling job/).disabled]).toEqual([0, true]);
  });

  it('preserves LiveBench/LiveLabelJob snapshots across features=null outage, treats 501 as terminal, and rejects stale put()', async () => {
    const mockApi = setupHub('normal', { features: ['vision_bench', 'agent_labeling'], bumpEpoch: true });
    const [benchSpy, jobSpy] = [vi.spyOn(mockApi, 'bench'), vi.spyOn(mockApi, 'labelJob')];
    const [benches, jobs] = await Promise.all([mockApi.benches(), mockApi.labelJobs()]);
    let lb!: LiveBench; let ll!: LiveLabelJob;
    mountRoot(() => { lb = new LiveBench(() => benches[0]!.id); ll = new LiveLabelJob(() => jobs[0]!.id); });
    flush();
    await until(() => lb.bench?.id === benches[0]!.id && ll.job?.id === jobs[0]!.id, 'snapshots loaded');
    const [bCalls, jCalls] = [benchSpy.mock.calls.length, jobSpy.mock.calls.length];
    for (const feat of [null, ['vision_bench', 'agent_labeling']] as const) {
      hub.features = feat; flush();
      expect([lb.bench?.id, ll.job?.id, benchSpy.mock.calls.length, jobSpy.mock.calls.length]).toEqual([benches[0]!.id, jobs[0]!.id, bCalls, jCalls]);
    }
    unmountViews();

    vi.useFakeTimers();
    const { api, calls } = spyMockServerApi();
    const [unsubBench, unsubLabel] = [vi.fn(), vi.fn()];
    calls.benchEvents.mockImplementation(() => unsubBench);
    calls.labelEvents.mockImplementation(() => unsubLabel);
    setupHub(api, { mode: 'live', features: null, bumpEpoch: true });
    let lb501!: LiveBench; let ll501!: LiveLabelJob;
    mountRoot(() => { lb501 = new LiveBench(() => 'bn_501'); ll501 = new LiveLabelJob(() => 'lj_501'); });
    flush();
    await tickFake(15_000);
    expect([calls.bench.mock.calls.length, calls.labelJob.mock.calls.length, unsubBench.mock.calls.length, unsubLabel.mock.calls.length]).toEqual([1, 1, 1, 1]);
    expect(lb501.error).toBeInstanceOf(ApiError);
    expect(ll501.error).toBeInstanceOf(ApiError);
    unmountViews();

    vi.useRealTimers();
    setupHub('normal', { features: null, bumpEpoch: true });
    const jobId = signal<string | null>(jobs[0]!.id);
    let labelStore!: LiveLabelJob;
    mountRoot(() => { labelStore = new LiveLabelJob(() => jobId.get()); });
    flush();
    await until(() => labelStore.job?.id === jobs[0]!.id, 'labelStore loaded');
    const staleMark = labelStore.mark();
    jobId.set(null); flush();
    labelStore.put([{ id: 'stale_img', name: 'stale.jpg' } as unknown as LabelImage], staleMark);
    expect([labelStore.images, labelStore.job]).toEqual([[], undefined]);
  });

  it('guards rowNav popovers, enforces Leaderboard desktop widths, and defers fadeScroll ResizeObserver writes via RAF', () => {
    const t = hostEl('table');
    t.innerHTML = '<tbody><tr data-row data-id="r0"><td>r0</td></tr><tr data-row data-id="r1"><td>r1</td></tr></tbody>';
    const rows = qa<HTMLTableRowElement>('tr', t);
    const nav = rowNav(t);
    onTeardown(() => nav.destroy());
    const tip = hostEl('div'); tip.setAttribute('popover', 'manual'); tip.setAttribute('role', 'tooltip');
    const infoPop = hostEl('div'); infoPop.setAttribute('popover', 'auto');
    let openEl: HTMLElement | null = tip;
    const origQS = document.querySelector.bind(document);
    vi.spyOn(document, 'querySelector').mockImplementation((sel: string) =>
      sel.includes(':popover-open') ? (openEl && openEl.matches(sel.replace(':popover-open', '')) ? openEl : null) : origQS(sel),
    );
    (document.activeElement as HTMLElement | null)?.blur();
    fireKey(window, 'j');
    expect(document.activeElement).toBe(rows[0]);
    openEl = infoPop;
    (document.activeElement as HTMLElement | null)?.blur();
    fireKey(window, 'j');
    expect(document.activeElement).not.toBe(rows[0]);

    const src = readSource('src/routes/bench/Leaderboard.tsx');
    expect([src.includes('container-type'), src.includes('@container')]).toEqual([false, false]);
    for (const w of ['width: 96px;', 'width: 188px;', 'width: 148px;', 'width: 100px;']) expect(src).toContain(w);
    expect(src.slice(src.indexOf('@media (max-width: 1279px)'))).not.toMatch(/\.board\s+th\.(map|ran|score)/);

    const ro = stubResizeObserver();
    const af = stubAnimationFrames();
    const el = hostEl('div');
    let scrollWidth = 300;
    Object.defineProperty(el, 'scrollWidth', { get: () => scrollWidth });
    Object.defineProperty(el, 'clientWidth', { get: () => 300 });
    const handle = fadeScroll(el);
    expect([el.dataset.fade, el.hasAttribute('tabindex')]).toEqual([undefined, false]);
    scrollWidth = 500; ro.trigger(); ro.trigger();
    expect([af.raf.mock.calls.length, el.dataset.fade]).toEqual([1, undefined]);
    af.runFrames(16);
    expect([el.dataset.fade, el.tabIndex]).toEqual(['end', 0]);
    scrollWidth = 300; ro.trigger();
    expect(af.size()).toBe(1);
    handle.destroy();
    expect([af.caf.mock.calls.length, af.size(), ro.disconnect.mock.calls.length]).toEqual([1, 0, 1]);
  });
});
